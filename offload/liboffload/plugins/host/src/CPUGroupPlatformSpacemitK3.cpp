//===- CPUGroupPlatformSpacemitK3.cpp - SpacemiT K3 CPU groups --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Downstream only: the CPU-group platform of the SpacemiT K3, which has X100
// CPUs (VLEN 256) and A100 CPUs (VLEN 1024). A100 CPUs are locked for every
// thread until that thread writes 0 to /proc/set_ai_thread, which unlocks the
// calling thread only.
//
// The device tree decides only a CPU's class. Permission to use A100 CPUs is
// the board owner's rule for this job: the process runs with effective user ID
// 0. Without it no CPU is admitted. An X100 CPU is never admitted: X100 CPUs
// outside the process's start-up set stay refused.
//
// This file and the root routine are built for rv64gc: the root runs them on
// its creator's X100 CPU before it unlocks itself, and a thread that has used
// vector instructions there must not move to an A100.
//
//===----------------------------------------------------------------------===//

#include "CPUGroupPlatform.h"
#include "CPUGroups.h"

#include "Shared/Debug.h"

#include "llvm/ADT/StringRef.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/auxv.h>
#include <unistd.h>
#include <vector>

using namespace llvm;
using namespace llvm::offload::debug;

namespace llvm::offload::plugin::cpugroups {
namespace {

enum class CPUClass : unsigned char { Unknown, X100, A100 };

/// Vector lengths in bits, as probe P2 measured them on this board.
constexpr unsigned X100VLen = 256, A100VLen = 1024;

struct Machine {
  std::vector<CPUClass> Class; ///< By OS CPU ID.
  std::vector<int> Online;
};

CPUClass readClass(int CPU) {
  std::string Path = "/sys/devices/system/cpu/cpu" + std::to_string(CPU) +
                     "/of_node/compatible";
  int Fd = open(Path.c_str(), O_RDONLY | O_CLOEXEC);
  if (Fd < 0)
    return CPUClass::Unknown;
  char Buf[256];
  ssize_t N = read(Fd, Buf, sizeof(Buf));
  close(Fd);
  if (N <= 0)
    return CPUClass::Unknown;
  // A NUL-separated list of compatible strings.
  SmallVector<StringRef, 4> Names;
  StringRef(Buf, N).split(Names, '\0', /*MaxSplit=*/-1, /*KeepEmpty=*/false);
  bool X100 = false, A100 = false;
  for (StringRef Name : Names) {
    X100 |= Name == "spacemit,x100";
    A100 |= Name == "spacemit,a100";
  }
  if (X100 == A100)
    return CPUClass::Unknown;
  return X100 ? CPUClass::X100 : CPUClass::A100;
}

/// Read once, by the host thread that initializes the plugin and before any
/// root exists; roots only read it.
const Machine &machine() {
  static const Machine M = [] {
    Machine M;
    auto Possible = readSysCPUList("/sys/devices/system/cpu/possible");
    auto Online = readSysCPUList("/sys/devices/system/cpu/online");
    if (!Possible || !Online) {
      consumeError(Possible.takeError());
      consumeError(Online.takeError());
      return M;
    }
    for (int CPU : *Possible) {
      if (static_cast<size_t>(CPU) >= M.Class.size())
        M.Class.resize(CPU + 1, CPUClass::Unknown);
      M.Class[CPU] = readClass(CPU);
    }
    M.Online = std::move(*Online);
    return M;
  }();
  return M;
}

CPUClass classOf(int CPU) {
  const Machine &M = machine();
  if (CPU < 0 || static_cast<size_t>(CPU) >= M.Class.size())
    return CPUClass::Unknown;
  return M.Class[CPU];
}

/// The class all CPUs of the group share, or an error.
Expected<CPUClass> groupClass(const CPUGroup &Group) {
  bool X100 = false, A100 = false;
  for (int CPU : Group.CPUs) {
    switch (classOf(CPU)) {
    case CPUClass::X100:
      X100 = true;
      break;
    case CPUClass::A100:
      A100 = true;
      break;
    case CPUClass::Unknown:
      return createStringError(inconvertibleErrorCode(),
                               "CPU " + std::to_string(CPU) + " of group '" +
                                   Group.Name +
                                   "' is neither an X100 nor an A100 CPU");
    }
  }
  if (X100 && A100)
    return createStringError(inconvertibleErrorCode(),
                             "group '" + Group.Name +
                                 "' mixes X100 and A100 CPUs; a thread cannot "
                                 "move between vector lengths 256 and 1024");
  return A100 ? CPUClass::A100 : CPUClass::X100;
}

} // namespace

std::vector<int> platformAdmittedCPUs() {
  const Machine &M = machine();
  bool OwnerRule = geteuid() == 0;
  std::vector<int> Admitted;
  if (OwnerRule)
    for (int CPU : M.Online)
      if (classOf(CPU) == CPUClass::A100)
        Admitted.push_back(CPU);
  std::string List;
  for (int CPU : Admitted)
    (List.empty() ? List : List += ",") += std::to_string(CPU);
  ODBG(OLDT_Init) << "spacemit-k3: A100 CPUs "
                  << (OwnerRule ? "admitted (effective user ID 0): "
                                : "not admitted (effective user ID is not 0)")
                  << List << "; AT_MINSIGSTKSZ " << getauxval(AT_MINSIGSTKSZ);
  return Admitted;
}

Error platformPrepareRootThread(const CPUGroup &Group) {
  auto ClassOrErr = groupClass(Group);
  if (!ClassOrErr)
    return ClassOrErr.takeError();
  if (*ClassOrErr == CPUClass::X100)
    return Error::success();
  if (geteuid() != 0)
    return createStringError(inconvertibleErrorCode(),
                             "A100 root requires effective user ID 0");
  // Unlocks this root only. Its workers, created by it after the unlock,
  // inherit it (probe P3).
  int Fd = open("/proc/set_ai_thread", O_WRONLY | O_CLOEXEC);
  if (Fd < 0)
    return createStringError(inconvertibleErrorCode(),
                             std::string("open /proc/set_ai_thread: ") +
                                 strerror(errno));
  ssize_t N = write(Fd, "0", 1);
  int WriteErrno = errno;
  if (close(Fd) && N == 1)
    return createStringError(inconvertibleErrorCode(),
                             std::string("close /proc/set_ai_thread: ") +
                                 strerror(errno));
  if (N != 1)
    return createStringError(
        inconvertibleErrorCode(),
        std::string("write /proc/set_ai_thread: ") +
            (N < 0 ? strerror(WriteErrno) : "short write"));
  return Error::success();
}

std::optional<unsigned> platformVectorBits(const CPUGroup &Group) {
  // The smallest VLEN of the group's CPUs. A group that mixes the classes gets
  // the X100's, so its image is judged on that and its root then fails with
  // the mixed-group message before it unlocks anything.
  bool X100 = false;
  for (int CPU : Group.CPUs) {
    CPUClass Class = classOf(CPU);
    if (Class == CPUClass::Unknown)
      return std::nullopt;
    X100 |= Class == CPUClass::X100;
  }
  return X100 ? X100VLen : A100VLen;
}

std::vector<std::string> platformExtensions(const std::vector<int> &CPUs) {
  // SpacemiT's matrix extensions (IME), which the board's kernel reports
  // nowhere. Measured by running every instruction LLVM knows: A100 CPUs have
  // both versions. X100 CPUs have version 1 and only a part of version 2,
  // without its 4-bit, sparse and floating-point instructions.
  bool X100 = false;
  for (int CPU : CPUs) {
    CPUClass Class = classOf(CPU);
    if (Class == CPUClass::Unknown)
      return {};
    X100 |= Class == CPUClass::X100;
  }
  if (CPUs.empty())
    return {};
  if (X100)
    return {"xsmtvdot"};
  return {"xsmtvdot", "xsmtvdotii"};
}

const char *platformName() { return "spacemit-k3"; }

} // namespace llvm::offload::plugin::cpugroups

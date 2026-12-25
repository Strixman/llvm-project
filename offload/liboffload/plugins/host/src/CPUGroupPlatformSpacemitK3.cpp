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
#include "CPUGroupSpacemitK3DMA.h"
#include "CPUGroups.h"

#include "Shared/Debug.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <iterator>
#include <memory>
#include <string>
#include <sys/auxv.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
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

//===----------------------------------------------------------------------===//
// Tightly coupled memory (TCM)
//
// Each pair of A100 CPUs has two blocks of uncached memory, 384 KiB each, next
// to it. By the vendor's convention the first is for the pair's first CPU.
//
// Measured on this board:
//  - AMOs on a block fault. LR/SC fault on the pair's own blocks; on another
//    pair's they do not fault, SC fails, and the word is overwritten.
//  - Another pair's block is far slower than DRAM (0.3 GB/s to read).
//  - Byte-wide vector accesses from an X100 CPU transfer wrong data, so glibc's
//    memcpy and memset must not touch a block there.
//
// Restrict these blocks to private allocations. A team may use atomics even
// when all its threads are bound to one pair.
//
// The driver describes the blocks and maps them, but knows no owners. Programs
// agree on those through the vendor's libspine_tcm, which is loaded only when a
// block is used. The mapping comes from the driver: the library ends its own in
// an exit handler, when a region may still run.
//===----------------------------------------------------------------------===//

namespace {

// The driver's interface, drivers/misc/tcm.c in the board's kernel. The
// request numbers encode the size of an int, not that of the structures.
struct TCMInfo {
  void *Base;
  size_t BlockSize;
  size_t BlockNum;
};
struct TCMBlockInfo {
  uint32_t BlockId;
  uint32_t Reserved;
  uint64_t Phys;
  uint64_t Size;
  uint64_t CPUAffinityMask;
};
constexpr unsigned long TCMInfoGet = _IOR('c', 7, int);
constexpr unsigned long TCMBlockInfoGet = _IOWR('c', 9, int);
constexpr const char *TCMDevice = "/dev/tcm";

/// Entry points of libspine_tcm, all set or all null.
struct SpineTCM {
  void *(*TryWait)(int Id, size_t TimeoutUs) = nullptr;
  int (*ForceRelease)(int Id) = nullptr;
};

SpineTCM loadSpineTCM() {
  // libspine_tcm 3 installs handlers for these synchronous faults. Avoid
  // touching unrelated signals (including application and real-time signals).
  constexpr int Signals[] = {SIGILL, SIGABRT, SIGBUS, SIGFPE, SIGSEGV};
  struct sigaction Saved[std::size(Signals)];
  for (size_t I = 0; I < std::size(Signals); ++I)
    if (sigaction(Signals[I], nullptr, &Saved[I]))
      return {};
  void *Lib = dlopen("libspine_tcm.so.3", RTLD_NOW | RTLD_LOCAL);
  bool Restored = true;
  for (size_t I = 0; I < std::size(Signals); ++I)
    if (sigaction(Signals[I], &Saved[I], nullptr))
      Restored = false;
  if (!Restored) {
    MESSAGE0(
        "spacemit-k3: unable to restore signal handlers after loading TCM");
    return {};
  }
  if (!Lib) {
    ODBG(OLDT_Init) << "spacemit-k3: no TCM: " << dlerror();
    return {};
  }
  auto Available =
      reinterpret_cast<int (*)()>(dlsym(Lib, "spine_tcm_runtime_is_available"));
  SpineTCM Entries;
  Entries.TryWait = reinterpret_cast<void *(*)(int, size_t)>(
      dlsym(Lib, "spine_tcm_runtime_mem_try_wait"));
  Entries.ForceRelease = reinterpret_cast<int (*)(int)>(
      dlsym(Lib, "spine_tcm_runtime_mem_force_release"));
  if (!Available || !Entries.TryWait || !Entries.ForceRelease || !Available()) {
    ODBG(OLDT_Init) << "spacemit-k3: no TCM: libspine_tcm is not usable";
    return {};
  }
  return Entries;
}

const SpineTCM &spineTCM() {
  static const SpineTCM Entries = loadSpineTCM();
  return Entries;
}

/// Word by word: right on every CPU of the board, unlike memset.
void zeroTCM(void *Mem, size_t Size) {
  auto *P = static_cast<volatile uint64_t *>(Mem);
  for (size_t I = 0; I < Size / sizeof(uint64_t); ++I)
    P[I] = 0;
  std::atomic_thread_fence(std::memory_order_seq_cst);
}

void *mapTCM(uint32_t Id, size_t Size) {
  int Fd = open(TCMDevice, O_RDWR | O_CLOEXEC);
  if (Fd < 0)
    return nullptr;
  // The driver lays the blocks out one after the other.
  void *Mem = mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_SHARED, Fd,
                   static_cast<off_t>(Id) * static_cast<off_t>(Size));
  close(Fd);
  return Mem == MAP_FAILED ? nullptr : Mem;
}

void *acquireTCM(uint32_t Id, size_t Size) {
  const SpineTCM &Lib = spineTCM();
  if (!Lib.TryWait)
    return nullptr;
  if (!Lib.TryWait(Id, /*TimeoutUs=*/1000)) {
    static std::atomic_flag Reported = ATOMIC_FLAG_INIT;
    if (!Reported.test_and_set())
      MESSAGE("TCM block %u is in use by another program, or one ended without "
              "releasing it (see spacemit-tcm-smi); using allocator fallback",
              Id);
    return nullptr;
  }
  void *Mem = mapTCM(Id, Size);
  if (Mem) {
    zeroTCM(Mem, Size); // what the last owner left
    if (SpacemitK3DMA *DMA = SpacemitK3DMA::get())
      DMA->addTCM(Mem, Size);
  } else if (Lib.ForceRelease(Id) != 0)
    MESSAGE("spacemit-k3: failed to return unmapped TCM block %u", Id);
  return Mem;
}

void releaseTCM(uint32_t Id, void *Mem, size_t Size) {
  if (SpacemitK3DMA *DMA = SpacemitK3DMA::get(); DMA && !DMA->removeTCM(Mem)) {
    MESSAGE("spacemit-k3: a DMA copy still uses TCM block %u; not returned",
            Id);
    return;
  }
  zeroTCM(Mem, Size);
  if (munmap(Mem, Size) != 0) {
    MESSAGE("spacemit-k3: failed to unmap TCM block %u: %s", Id,
            strerror(errno));
    return;
  }
  // An ordinary release works only on the thread that acquired the block,
  // which may have ended. This process does own the block.
  if (spineTCM().ForceRelease(Id) != 0)
    MESSAGE("spacemit-k3: failed to return TCM block %u", Id);
}

} // namespace

std::vector<LocalMemoryRegion> platformLocalMemory(const CPUGroup &Group) {
  auto ClassOrErr = groupClass(Group);
  if (!ClassOrErr) {
    consumeError(ClassOrErr.takeError()); // the root reports it
    return {};
  }
  if (*ClassOrErr != CPUClass::A100)
    return {};
  int Fd = open(TCMDevice, O_RDWR | O_CLOEXEC);
  if (Fd < 0) {
    ODBG(OLDT_Init) << "spacemit-k3: no TCM: open " << TCMDevice << ": "
                    << strerror(errno);
    return {};
  }
  std::vector<LocalMemoryRegion> Regions;
  TCMInfo Info = {};
  // This mapping ABI uses a linear file offset even though the second
  // cluster has a non-contiguous physical base. Reject an unknown layout
  // before publishing any entry, including a partially readable pair.
  constexpr size_t Size = 384 * 1024;
  constexpr unsigned Count = 8;
  bool Valid = ioctl(Fd, TCMInfoGet, &Info) == 0 && Info.BlockNum == Count &&
               Info.BlockSize == Size;
  for (unsigned Id = 0; Valid && Id < Count; ++Id) {
    TCMBlockInfo Block = {};
    Block.BlockId = Id;
    const uint64_t Mask = uint64_t(3) << (8 + (Id & ~1u));
    const uint64_t Phys = (Id / 4) * 0x2000000ULL + (Id % 4) * Size;
    Valid = ioctl(Fd, TCMBlockInfoGet, &Block) == 0 && Block.BlockId == Id &&
            Block.Size == Size && Block.CPUAffinityMask == Mask &&
            Block.Phys == Phys;
  }
  close(Fd);
  if (!Valid) {
    ODBG(OLDT_Init) << "spacemit-k3: unsupported or incomplete TCM layout";
    return {};
  }
  for (unsigned Id = 0; Id < Count; ++Id) {
    const int Home = 8 + Id;
    if (!is_contained(Group.CPUs, Home))
      continue;
    const int First = Home & ~1;
    auto Mem = std::make_shared<void *>(nullptr);
    Regions.push_back({Size,
                       {First, First + 1},
                       Home,
                       /*Shareable=*/false,
                       [=] { return *Mem = acquireTCM(Id, Size); },
                       [=] { releaseTCM(Id, *Mem, Size); }});
  }
  return Regions;
}

CopyEngine *platformCopyEngine() { return SpacemitK3DMA::get(); }
} // namespace llvm::offload::plugin::cpugroups

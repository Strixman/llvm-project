//===- CPUGroupPlatform.h - Platform hooks for CPU groups -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// What a platform may add to CPU groups. Exactly one implementation is linked:
// CPUGroupPlatformDefault.cpp unless a platform's own build replaces it.
//
//===----------------------------------------------------------------------===//

#ifndef OFFLOAD_PLUGINS_HOST_CPUGROUPPLATFORM_H
#define OFFLOAD_PLUGINS_HOST_CPUGROUPPLATFORM_H

#include "CPUGroups.h"

#include "llvm/Support/Error.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace llvm::offload::plugin::cpugroups {
/// CPUs outside the job's start-up affinity that this job may still use.
std::vector<int> platformAdmittedCPUs();
/// Runs first on a group's root thread. An error fails the device.
Error platformPrepareRootThread(const CPUGroup &Group);
/// Facts the image check needs and the kernel cannot report, e.g. VLEN.
std::optional<unsigned> platformVectorBits(const CPUGroup &Group);
/// The same for extensions: those that every CPU of CPUs has. Asked for each
/// group and for the CPUs that load images.
std::vector<std::string> platformExtensions(const std::vector<int> &CPUs);
const char *platformName();

/// Fast memory next to some CPUs of a group. Atomic operations and accesses by
/// other CPUs need not work in it.
struct LocalMemoryRegion {
  size_t Size;
  /// CPUs that reach it fast, and the one it is meant for.
  std::vector<int> CPUs;
  int HomeCPU;
  /// Whether a team may share it, if every CPU of the group reaches it fast.
  /// OpenMP lets programs use atomic operations on team memory, so a platform
  /// should allow this only if they work.
  bool Shareable;
  /// Called on a group thread. Failed acquisitions may be retried. Returns
  /// memory, zeroed and aligned to 128 bytes, or null if it cannot be used.
  std::function<void *()> Acquire;
  /// Called after retirement or to roll back an acquisition, if Acquire
  /// returned memory. Not called if the process exits while a region runs.
  std::function<void()> Release;
};
std::vector<LocalMemoryRegion> platformLocalMemory(const CPUGroup &Group);

/// Hardware that copies memory while the CPUs do something else. Any thread of
/// the process may use it, but never a fork child.
class CopyEngine {
public:
  enum class Status { Running, Done, Failed };

  virtual ~CopyEngine() = default;
  /// Start to copy, and return a nonzero ticket for query(). Returns 0, having
  /// done nothing, if a CPU has to do this copy or does it faster.
  virtual uint64_t start(void *Dst, const void *Src, size_t Size) = 0;
  /// The state of a copy, without waiting. Neither range may be reused while it
  /// is Running. Any other answer is final and ends the ticket.
  virtual Status query(uint64_t Ticket) = 0;
  /// Memory that the engine can reach, or null if ordinary memory should do.
  virtual void *allocate(size_t Size) = 0;
  /// Free memory that came from allocate(). False if Ptr did not.
  virtual bool free(void *Ptr) = 0;
};
/// The engine, which is never destroyed, or null.
CopyEngine *platformCopyEngine();
} // namespace llvm::offload::plugin::cpugroups

#endif // OFFLOAD_PLUGINS_HOST_CPUGROUPPLATFORM_H

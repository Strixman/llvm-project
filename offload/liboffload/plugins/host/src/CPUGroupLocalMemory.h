//===- CPUGroupLocalMemory.h - Core-local memory of a group ----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Hands the core-local memory that the platform offers for one CPU group to
// libomp, and gives it back to the platform when the group no longer uses it.
//
// Memory is acquired at the first allocation from it. It is released when the
// device is deinitialized, or at process exit if that comes first: the exit
// handler is registered after the platform loaded what it needs to acquire
// the memory, so it runs before that is torn down.
//
//===----------------------------------------------------------------------===//

#ifndef OFFLOAD_PLUGINS_HOST_CPUGROUPLOCALMEMORY_H
#define OFFLOAD_PLUGINS_HOST_CPUGROUPLOCALMEMORY_H

#include "CPUGroupPlatform.h"

#include "Shared/CPUDomain.h"

#include <functional>
#include <mutex>
#include <vector>

namespace llvm::offload::plugin::cpugroups {

class LocalMemory {
public:
  /// libomp's set_local_memory, or empty if this libomp has none.
  using SetTy = std::function<int(int, const kmp_cpu_local_region_t *, int)>;
  /// Runs its argument while no region of the group runs and returns true, or
  /// returns false without running it.
  using IfIdleTy = std::function<bool(const std::function<void()> &)>;

  LocalMemory(std::vector<LocalMemoryRegion> Regions, SetTy Set);
  ~LocalMemory();
  LocalMemory(const LocalMemory &) = delete;
  LocalMemory &operator=(const LocalMemory &) = delete;

  /// How the exit handler finds out whether the group is idle. Set it before
  /// publish().
  void setIfIdle(IfIdleTy Fn) { IfIdle = std::move(Fn); }

  /// Offer the regions to libomp as device DeviceNum's. False if it refused.
  bool publish(int DeviceNum);

  /// Take the regions back from libomp and release what was acquired. No
  /// region of the group may be running.
  void retire();

private:
  struct Entry {
    LocalMemoryRegion Region;
    LocalMemory *Owner;
    bool Held = false; // guarded by Owner->Lock
  };

  static void *acquire(void *Ctx);
  static void atExit();
  void retireImpl();
  void retireAtExit();

  std::vector<Entry> Entries; // libomp keeps pointers to the elements
  const SetTy Set;
  IfIdleTy IfIdle;
  int DeviceNum = -1;
  std::mutex Lock;
  bool Closed = false; // nothing is acquired anymore
};

} // namespace llvm::offload::plugin::cpugroups

#endif // OFFLOAD_PLUGINS_HOST_CPUGROUPLOCALMEMORY_H

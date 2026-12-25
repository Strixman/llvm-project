//===- CPUGroupLocalMemory.cpp - Core-local memory of a group -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CPUGroupLocalMemory.h"
#include "CPUGroupRoot.h"

#include "llvm/ADT/STLExtras.h"

#include <cstdlib>
#include <utility>

using namespace llvm;
using namespace llvm::offload::plugin::cpugroups;

namespace {
/// The objects that hold memory. Never destroyed: the exit handler uses it.
struct HoldersTy {
  // Serialize the exit snapshot with device retirement. Never hold the
  // list lock across a callback into libomp or a group root.
  std::mutex Retirement;
  std::mutex Lock;
  bool Closing = false;
  std::vector<LocalMemory *> List;
};
HoldersTy &holders() {
  static auto *Holders = new HoldersTy;
  return *Holders;
}
} // namespace

LocalMemory::LocalMemory(std::vector<LocalMemoryRegion> Regions, SetTy Set)
    : Set(std::move(Set)) {
  for (LocalMemoryRegion &Region : Regions)
    Entries.push_back({std::move(Region), this});
}

LocalMemory::~LocalMemory() { retire(); }

bool LocalMemory::publish(int Num) {
  if (Entries.empty() || !Set)
    return Entries.empty();
  std::vector<kmp_cpu_local_region_t> Table;
  for (Entry &E : Entries)
    Table.push_back({E.Region.Size, E.Region.CPUs.data(),
                     static_cast<int>(E.Region.CPUs.size()), E.Region.HomeCPU,
                     E.Region.Shareable, acquire, &E});
  if (Set(Num, Table.data(), static_cast<int>(Table.size())) != 0)
    return false;
  DeviceNum = Num;
  return true;
}

// Called by libomp on a thread of the group.
void *LocalMemory::acquire(void *Ctx) {
  Entry &E = *static_cast<Entry *>(Ctx);
  LocalMemory &Self = *E.Owner;
  auto &H = holders();
  {
    std::lock_guard<std::mutex> Guard(Self.Lock);
    // Even groups that never acquired a block must stop calling the
    // platform before its exit handlers run. Recheck after acquisition.
    std::lock_guard<std::mutex> HoldersGuard(H.Lock);
    if (Self.Closed || H.Closing)
      return nullptr;
  }
  // libomp serializes each region's callback and pins its table. Independent
  // regions can map and clear their blocks concurrently.
  void *Mem = E.Region.Acquire();
  if (!Mem)
    return nullptr;
  {
    std::lock_guard<std::mutex> Guard(Self.Lock);
    std::lock_guard<std::mutex> HoldersGuard(H.Lock);
    if (!Self.Closed && !H.Closing) {
      // Register after loading the platform library so we run before it.
      static const int Registered = std::atexit(atExit);
      if (Registered == 0) {
        E.Held = true;
        if (!is_contained(H.List, &Self))
          H.List.push_back(&Self);
        return Mem;
      }
    }
  }
  // No allocation has been handed out from this block.
  E.Region.Release();
  return nullptr;
}

void LocalMemory::retire() {
  auto &H = holders();
  std::lock_guard<std::mutex> Guard(H.Retirement);
  retireImpl();
  std::lock_guard<std::mutex> HoldersGuard(H.Lock);
  llvm::erase(H.List, this);
}

void LocalMemory::retireImpl() {
  // libomp first: after that it neither hands out nor acquires this memory.
  if (DeviceNum >= 0)
    Set(DeviceNum, nullptr, 0);
  DeviceNum = -1;
  std::lock_guard<std::mutex> Guard(Lock);
  Closed = true;
  for (Entry &E : Entries)
    if (std::exchange(E.Held, false))
      E.Region.Release();
}

void LocalMemory::retireAtExit() {
  if (IfIdle && IfIdle([this] { retireImpl(); }))
    return;
  // exit() while a region runs. It may still use the memory, and later the
  // platform may be unable to take it back, so it stays acquired.
  std::lock_guard<std::mutex> Guard(Lock);
  Closed = true;
  for (Entry &E : Entries)
    E.Held = false;
}

void LocalMemory::atExit() {
  // A fork child inherits this handler, but the memory is the parent's.
  if (GroupRoot::inForkChild())
    return;
  auto &H = holders();
  std::lock_guard<std::mutex> Guard(H.Retirement);
  std::vector<LocalMemory *> List;
  {
    std::lock_guard<std::mutex> HoldersGuard(H.Lock);
    H.Closing = true;
    List.swap(H.List);
  }
  for (LocalMemory *M : List)
    M->retireAtExit();
}

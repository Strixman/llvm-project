//===- CPUGroupSpacemitK3DMA.h - Copy engine of the SpacemiT K3 -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Downstream only: the AI DMA of the K3. It copies between memory of its own
// driver and tightly coupled memory (TCM), in any combination, and reaches
// nothing else.
//
//===----------------------------------------------------------------------===//

#ifndef OFFLOAD_PLUGINS_HOST_CPUGROUPSPACEMITK3DMA_H
#define OFFLOAD_PLUGINS_HOST_CPUGROUPSPACEMITK3DMA_H

#include "CPUGroupPlatform.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <utility>

namespace llvm::offload::plugin::cpugroups {

class SpacemitK3DMA final : public CopyEngine {
public:
  /// The engine of this process, or null if the board's kernel has no usable
  /// driver or LIBOMPTARGET_SPACEMIT_K3_DMA=0 is set.
  static SpacemitK3DMA *get();

  uint64_t start(void *Dst, const void *Src, size_t Size) override;
  Status query(uint64_t Ticket) override;
  void *allocate(size_t Size) override;
  bool free(void *Ptr) override;

  /// Let copies use a mapped TCM block.
  void addTCM(void *Block, size_t Size);
  /// Undo addTCM() and wait until no copy can touch the block. The driver does
  /// not keep TCM for a running copy, so on false it must stay mapped and
  /// reserved.
  bool removeTCM(void *Block);

private:
  static constexpr unsigned NumSlots = 32;
  struct Slot;

  /// Memory the engine reaches. A single request must not cross a multiple of
  /// Unit, counted from the start.
  struct Range {
    size_t Size;
    size_t Unit;
  };
  using RangeMap = std::map<uintptr_t, Range>;

  SpacemitK3DMA(int MemoryFd, int ListFd, Slot *Slots);
  RangeMap::const_iterator find(uintptr_t Addr, size_t Size) const;
  bool submit(uint32_t Mask);
  void trimUnused(size_t Limit);

  const int MemoryFd, ListFd;
  Slot *const Slots;
  const size_t MinCopy; ///< Smaller copies are left to the CPU.
  /// Writing DoorbellValue here makes the driver look at the slots. Null if
  /// that takes a system call.
  volatile uint32_t *Doorbell = nullptr;
  uint32_t DoorbellValue = 0;

  std::mutex Lock; ///< Guards what follows, and taking slots.
  RangeMap Ranges;
  size_t Allocated = 0;                         ///< Includes the unused memory.
  std::deque<std::pair<void *, size_t>> Unused; ///< Freed, but still mapped.
  size_t UnusedSize = 0;
  std::atomic<uint32_t> Busy{0}; ///< Slots that belong to a ticket.
  std::chrono::steady_clock::time_point Started[NumSlots];
};

} // namespace llvm::offload::plugin::cpugroups

#endif // OFFLOAD_PLUGINS_HOST_CPUGROUPSPACEMITK3DMA_H

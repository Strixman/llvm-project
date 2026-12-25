//===- CPUGroupSpacemitK3DMA.cpp - Copy engine of the SpacemiT K3 ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Downstream only. The interface is drivers/dma/ai_dma_dev.c of the board's
// kernel, with the fixes that added its SUBMIT request (k3dma2): earlier
// versions can panic the kernel, so without that request nothing is used.
//
// A process maps one page of 32 request slots. The kernel hands each submitted
// slot to one of eight engines, shared by the whole system, and writes the
// outcome into the slot. It resolves both addresses when a request starts, and
// accepts only its own allocations and TCM. Its allocations stay alive until a
// running copy ends, even if they are unmapped. TCM does not.
//
// Nothing stops a running copy. A caller that gives up on one could see it
// write to memory that has a new use, so query() never reports a copy that
// does not end as failed.
//
//===----------------------------------------------------------------------===//

#include "CPUGroupSpacemitK3DMA.h"

#include "Shared/Debug.h"
#include "Shared/EnvironmentVar.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

using namespace llvm;
using namespace llvm::offload::debug;
using namespace llvm::offload::plugin::cpugroups;

namespace {
constexpr unsigned long SubmitRequest = _IOW('H', 0xd0, uint32_t);
constexpr unsigned long GetDoorbellValue = 0;

enum : uint32_t { SlotFree, SlotSubmitted, SlotRunning, SlotDone, SlotError };

constexpr size_t PageSize = 4096;
/// Limits of one request, and what it needs both addresses to be aligned to.
/// The hardware does with 32 bytes, but cache lines are not split here.
constexpr size_t MinRequest = 512, MaxRequest = 4 << 20, Alignment = 64;
/// The driver's limit for one allocation.
constexpr size_t MaxBuffer = 4 << 20;

// Measured on this board. The time of a copy that fits in the 4 MiB L2 cache of
// a cluster depends on what is cached, and often one CPU is faster. At 8 MiB
// the engines are as fast as an A100 CPU and twice as fast as an X100 CPU. A
// large copy gains from several engines.
constexpr size_t DefaultMinCopy = 8 << 20, MinPart = 512 << 10;
constexpr size_t PartsPerCopy = 8;
// The driver's memory comes from a pool of 512 MiB that other drivers need as
// well. Smaller allocations, or ones no copy would use the engine for, get
// none.
constexpr size_t MinAllocation = 2 << 20, MaxAllocated = 256 << 20;
// Getting and clearing that memory takes longer than copying to it, so keep
// this much of what is freed for later allocations, as malloc() does.
constexpr size_t MaxUnused = 64 << 20;
/// Copies take at most a few milliseconds, even behind those of others.
constexpr std::chrono::seconds Stalled{5};
} // namespace

struct SpacemitK3DMA::Slot {
  uint64_t Src;
  uint64_t Dst;
  int32_t Pid;
  uint32_t Flags; // 0: a plain copy
  uint64_t Size;
  unsigned char Packing[48]; // unused by plain copies
  uint32_t Status;
  unsigned char Reserved[44];

  uint32_t status() const { return __atomic_load_n(&Status, __ATOMIC_ACQUIRE); }
  void setStatus(uint32_t S) { __atomic_store_n(&Status, S, __ATOMIC_RELEASE); }
  bool ended() const {
    uint32_t S = status();
    return S == SlotDone || S == SlotError;
  }
};

SpacemitK3DMA *SpacemitK3DMA::get() {
  static SpacemitK3DMA *Engine = []() -> SpacemitK3DMA * {
    static_assert(sizeof(Slot) * NumSlots == PageSize);
    static_assert(offsetof(Slot, Size) == 24 && offsetof(Slot, Status) == 80);
    const char *Env = getenv("LIBOMPTARGET_SPACEMIT_K3_DMA");
    if ((Env && StringRef(Env) == "0") ||
        sysconf(_SC_PAGESIZE) != static_cast<long>(PageSize))
      return nullptr;
    int MemoryFd = open("/dev/ai_dma", O_RDWR | O_CLOEXEC);
    int ListFd = open("/dev/aidma_list", O_RDWR | O_CLOEXEC);
    // Submitting nothing succeeds exactly if the driver has the request.
    uint32_t None = 0;
    void *List = MAP_FAILED;
    if (MemoryFd >= 0 && ListFd >= 0 &&
        ioctl(ListFd, SubmitRequest, &None) == 0)
      List = mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_SHARED, ListFd,
                  0);
    if (List == MAP_FAILED) {
      ODBG(OLDT_Init) << "spacemit-k3: no DMA: " << strerror(errno);
      if (MemoryFd >= 0)
        close(MemoryFd);
      if (ListFd >= 0)
        close(ListFd);
      return nullptr;
    }
    return new SpacemitK3DMA(MemoryFd, ListFd, static_cast<Slot *>(List));
  }();
  return Engine;
}

SpacemitK3DMA::SpacemitK3DMA(int MemoryFd, int ListFd, Slot *Slots)
    : MemoryFd(MemoryFd), ListFd(ListFd), Slots(Slots),
      MinCopy(UInt64Envar("LIBOMPTARGET_SPACEMIT_K3_DMA_MIN_COPY",
                          DefaultMinCopy)) {
  int Fd = open("/dev/dma_msi", O_RDWR | O_CLOEXEC);
  if (Fd >= 0) {
    void *Page =
        mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_SHARED, Fd, 0);
    if (Page != MAP_FAILED && ioctl(Fd, GetDoorbellValue, &DoorbellValue) == 0)
      Doorbell = static_cast<volatile uint32_t *>(Page);
    else if (Page != MAP_FAILED)
      munmap(Page, PageSize);
    close(Fd);
  }
  ODBG(OLDT_Init) << "spacemit-k3: DMA submits with "
                  << (Doorbell ? "a doorbell" : "a system call");
}

/// The range that holds all of [Addr, Addr + Size), or end().
SpacemitK3DMA::RangeMap::const_iterator SpacemitK3DMA::find(uintptr_t Addr,
                                                            size_t Size) const {
  auto It = Ranges.upper_bound(Addr);
  if (It == Ranges.begin())
    return Ranges.end();
  --It;
  size_t Offset = Addr - It->first;
  if (Offset >= It->second.Size || Size > It->second.Size - Offset)
    return Ranges.end();
  return It;
}

/// Hand over filled slots. On false none of them was.
bool SpacemitK3DMA::submit(uint32_t Mask) {
  if (!Doorbell)
    return ioctl(ListFd, SubmitRequest, &Mask) == 0;
  for (uint32_t Bits = Mask; Bits; Bits &= Bits - 1)
    Slots[countr_zero(Bits)].setStatus(SlotSubmitted);
  // The slots before the doorbell, which is device memory.
  std::atomic_thread_fence(std::memory_order_seq_cst);
#ifdef __riscv
  asm volatile("fence rw, o" ::: "memory");
#endif
  *Doorbell = DoorbellValue;
  return true;
}

uint64_t SpacemitK3DMA::start(void *DstPtr, const void *SrcPtr, size_t Size) {
  const auto Dst = reinterpret_cast<uintptr_t>(DstPtr);
  const auto Src = reinterpret_cast<uintptr_t>(SrcPtr);
  if (Size < MinCopy || (Dst | Src) % Alignment)
    return 0;
  const size_t Tail = Size % Alignment, Length = Size - Tail;
  uint32_t Mask = 0;
  {
    std::lock_guard<std::mutex> Guard(Lock);
    auto DstRange = find(Dst, Size), SrcRange = find(Src, Size);
    if (DstRange == Ranges.end() || SrcRange == Ranges.end() ||
        (Dst < Src + Size && Src < Dst + Size))
      return 0;
    auto LeftInUnit = [](uintptr_t Addr, RangeMap::const_iterator R) {
      return R->second.Unit - (Addr - R->first) % R->second.Unit;
    };
    const size_t Part = std::clamp(alignTo(Length / PartsPerCopy, PageSize),
                                   MinPart, MaxRequest);
    uint32_t Free = ~Busy.load(std::memory_order_acquire);
    for (size_t Done = 0, N; Done < Length; Done += N) {
      N = std::min({Part, Length - Done, LeftInUnit(Dst + Done, DstRange),
                    LeftInUnit(Src + Done, SrcRange)});
      // Leave a short remainder to its predecessor.
      if (Length - Done - N < MinRequest && Length - Done <= MaxRequest &&
          LeftInUnit(Dst + Done, DstRange) >= Length - Done &&
          LeftInUnit(Src + Done, SrcRange) >= Length - Done)
        N = Length - Done;
      if (N < MinRequest || !Free)
        return 0; // no slot was marked busy yet
      unsigned I = countr_zero(Free);
      Free &= Free - 1;
      Mask |= uint32_t(1) << I;
      Slot &S = Slots[I];
      S.Src = Src + Done;
      S.Dst = Dst + Done;
      S.Pid = getpid();
      S.Flags = 0;
      S.Size = N;
      Started[I] = std::chrono::steady_clock::now();
    }
    if (!submit(Mask))
      return 0;
    Busy.fetch_or(Mask, std::memory_order_relaxed);
  }
  ODBG(OLDT_DataTransfer) << "spacemit-k3: DMA copies " << Size << " bytes";
  if (Tail)
    std::memcpy(static_cast<char *>(DstPtr) + Length,
                static_cast<const char *>(SrcPtr) + Length, Tail);
  return Mask;
}

CopyEngine::Status SpacemitK3DMA::query(uint64_t Ticket) {
  const auto Mask = static_cast<uint32_t>(Ticket);
  bool Failed = false;
  for (uint32_t Bits = Mask; Bits; Bits &= Bits - 1) {
    unsigned I = countr_zero(Bits);
    if (!Slots[I].ended()) {
      auto Now = std::chrono::steady_clock::now();
      if (Now - Started[I] > Stalled) {
        Started[I] = Now;
        MESSAGE("spacemit-k3: a DMA copy of %zu bytes does not finish; still "
                "waiting (see the kernel log)",
                static_cast<size_t>(Slots[I].Size));
      }
      return Status::Running;
    }
    Failed |= Slots[I].status() == SlotError;
  }
  for (uint32_t Bits = Mask; Bits; Bits &= Bits - 1)
    Slots[countr_zero(Bits)].setStatus(SlotFree);
  Busy.fetch_and(~Mask, std::memory_order_release);
  return Failed ? Status::Failed : Status::Done;
}

void *SpacemitK3DMA::allocate(size_t Size) {
  if (Size < std::max(MinAllocation, MinCopy) || Size > MaxAllocated)
    return nullptr;
  Size = alignTo(Size, PageSize);
  {
    std::unique_lock<std::mutex> Guard(Lock);
    auto It = find_if(Unused, [=](auto &U) { return U.second == Size; });
    if (It != Unused.end()) {
      void *Mem = It->first;
      Unused.erase(It);
      UnusedSize -= Size;
      Ranges[reinterpret_cast<uintptr_t>(Mem)] = {Size, MaxBuffer};
      return Mem;
    }
    if (Size > MaxAllocated - Allocated) {
      Guard.unlock();
      trimUnused(/*Limit=*/0);
      Guard.lock();
    }
    if (Size > MaxAllocated - Allocated)
      return nullptr;
    Allocated += Size;
  }
  // Map as many of the driver's buffers as it takes next to each other.
  void *Mem = mmap(nullptr, Size, PROT_NONE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  bool Ok = Mem != MAP_FAILED;
  for (size_t Done = 0; Ok && Done < Size; Done += MaxBuffer)
    Ok = mmap(static_cast<char *>(Mem) + Done, std::min(MaxBuffer, Size - Done),
              PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, MemoryFd,
              0) != MAP_FAILED;
  if (!Ok && Mem != MAP_FAILED)
    munmap(Mem, Size);
  std::lock_guard<std::mutex> Guard(Lock);
  if (!Ok) {
    Allocated -= Size;
    return nullptr;
  }
  Ranges[reinterpret_cast<uintptr_t>(Mem)] = {Size, MaxBuffer};
  return Mem;
}

bool SpacemitK3DMA::free(void *Ptr) {
  size_t Size;
  {
    std::lock_guard<std::mutex> Guard(Lock);
    auto It = Ranges.find(reinterpret_cast<uintptr_t>(Ptr));
    if (It == Ranges.end())
      return false;
    Size = It->second.Size;
    Ranges.erase(It);
    Unused.emplace_back(Ptr, Size);
    UnusedSize += Size;
  }
  trimUnused(MaxUnused);
  return true;
}

/// Unmap unused memory, the oldest first, until at most Limit bytes are left.
void SpacemitK3DMA::trimUnused(size_t Limit) {
  std::unique_lock<std::mutex> Guard(Lock);
  while (UnusedSize > Limit) {
    auto [Mem, Size] = Unused.front();
    Unused.pop_front();
    UnusedSize -= Size;
    Guard.unlock(); // this takes long, and copies need the lock
    if (munmap(Mem, Size))
      MESSAGE("spacemit-k3: failed to unmap DMA memory: %s", strerror(errno));
    Guard.lock();
    Allocated -= Size;
  }
}

void SpacemitK3DMA::addTCM(void *Block, size_t Size) {
  std::lock_guard<std::mutex> Guard(Lock);
  Ranges[reinterpret_cast<uintptr_t>(Block)] = {Size, Size};
}

bool SpacemitK3DMA::removeTCM(void *Block) {
  uint32_t Mask;
  {
    std::lock_guard<std::mutex> Guard(Lock);
    Ranges.erase(reinterpret_cast<uintptr_t>(Block));
    Mask = Busy.load(std::memory_order_acquire);
  }
  // Whoever started these copies has waited for them, unless the process ends.
  // Each slot is watched until its copy ends or the slot has a new one, which
  // cannot use the block.
  const auto Deadline = std::chrono::steady_clock::now() + Stalled;
  for (uint32_t Bits = Mask; Bits; Bits &= Bits - 1) {
    const unsigned I = countr_zero(Bits);
    while ((Busy.load(std::memory_order_acquire) >> I & 1) &&
           !Slots[I].ended()) {
      if (std::chrono::steady_clock::now() > Deadline)
        return false;
      timespec Delay = {0, 50000};
      nanosleep(&Delay, nullptr);
    }
  }
  return true;
}

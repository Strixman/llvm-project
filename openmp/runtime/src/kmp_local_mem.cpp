//===- kmp_local_mem.cpp - Core-local memory of CPU domains ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Some CPUs have small, fast memory next to one or a few cores. The owner of a
// CPU domain describes it as regions: a size, the CPUs that reach it fast, and
// the one CPU it is meant for (its home). libomp serves two kinds of
// allocation from them:
//  - private (access:thread), from the region whose home is the CPU the
//    calling thread is bound to;
//  - shared (low-latency memory with access:pteam), only if the owner marked
//    the region shareable and every CPU of the domain reaches it fast.
// A request of these kinds that cannot be met takes the allocator's fallback.
//
// Atomic operations may not work in such memory, and other CPUs may not be
// able to use it, so all bookkeeping and locks are in ordinary memory.
//
//===----------------------------------------------------------------------===//

#include "kmp.h"

#include <limits.h>

#if KMP_CPU_DOMAINS_SUPPORTED
#include <atomic>
#include <new>
#include <pthread.h>
#include <time.h>

// An extent of a region, free or allocated. Extents tile the region.
struct kmp_local_block {
  size_t offset;
  size_t size;
  size_t size_orig; // size requested; 0 marks a free block
  kmp_allocator_t *pool; // allocator whose pool_used counts it, or nullptr
  kmp_local_block *next; // by offset
};

struct kmp_local_region {
  int device_num; // -1: inherited by a fork child, only looked up
  int home_cpu;
  bool shareable;
  kmp_affin_mask_t *cpus;
  size_t size;
  // Other regions can be searched without taking this region's lock.
  std::atomic<char *> base{nullptr};
  void *(*acquire)(void *);
  void *ctx;
  kmp_affin_mask_t *home_mask;
  kmp_local_region *next;
  // Keep the search fields away from frequently written metadata.
  char padding[CACHE_LINE];
  pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
  uint64_t retry_after; // monotonic milliseconds, zero until a failure
  // The head is never removed. Cache one split descriptor, so repeated
  // allocate/free of a private tile needs no ordinary heap allocations.
  kmp_local_block head;
  kmp_local_block *spare;
};

// No two allocations share a unit, and none is aligned to less.
static constexpr size_t KMP_LOCAL_MEM_UNIT = 128;

// Readers pin the registry while using a region. A writer can revoke the
// callbacks only after all users have dropped their region locks.
// Unrelated workers must not update a common reader count on every alloc
// and free. Writers are rare and take all stripes in increasing order.
struct alignas(CACHE_LINE) registry_stripe {
  pthread_rwlock_t lock = PTHREAD_RWLOCK_INITIALIZER;
};
static constexpr unsigned NumStripes = 32;
static registry_stripe registry[NumStripes];

static pthread_rwlock_t *reader_lock(int gtid) {
  return &registry[(unsigned)gtid % NumStripes].lock;
}
static kmp_local_region *__kmp_local_mem_regions = nullptr;
static std::atomic<bool> local_mem_active{false};
// Conservative bounds let ordinary frees bypass the registry altogether.
// They only widen until runtime shutdown.
static std::atomic<uintptr_t> lowest{UINTPTR_MAX}, highest{0};

static void include_range(uintptr_t start, size_t size) {
  uintptr_t lo = lowest.load(std::memory_order_relaxed);
  while (start < lo && !lowest.compare_exchange_weak(lo, start))
    ;
  uintptr_t hi = highest.load(std::memory_order_relaxed);
  while (start + size > hi && !highest.compare_exchange_weak(hi, start + size))
    ;
}

static uint64_t now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void __kmp_local_mem_free_region(kmp_local_region *r) {
  pthread_mutex_destroy(&r->lock);
  if (r->spare)
    __kmp_free(r->spare);
  while (kmp_local_block *b = r->head.next) {
    r->head.next = b->next;
    __kmp_free(b);
  }
  KMP_CPU_FREE(r->home_mask);
  KMP_CPU_FREE(r->cpus);
  r->~kmp_local_region();
  __kmp_free(r);
}

// Replace the regions of a device; none if num_regions is 0.
int __kmp_local_mem_set(int device_num, const kmp_cpu_local_region_t *regions,
                        int num_regions) {
  if (device_num < 0 || num_regions < 0 || (num_regions > 0 && !regions))
    return KMP_CPU_DOMAIN_INVALID;
  int max_cpu = (int)(__kmp_affin_mask_size * CHAR_BIT);
  for (int i = 0; i < num_regions; ++i) {
    const kmp_cpu_local_region_t &in = regions[i];
    if (!in.acquire || in.size < KMP_LOCAL_MEM_UNIT ||
        in.size > SIZE_MAX - (KMP_LOCAL_MEM_UNIT - 1) || !in.cpus ||
        in.num_cpus <= 0)
      return KMP_CPU_DOMAIN_INVALID;
    bool has_home = false;
    for (int c = 0; c < in.num_cpus; ++c) {
      if (in.cpus[c] < 0 || in.cpus[c] >= max_cpu)
        return KMP_CPU_DOMAIN_INVALID;
      has_home |= in.cpus[c] == in.home_cpu;
    }
    if (!has_home)
      return KMP_CPU_DOMAIN_INVALID;
  }

  for (auto &stripe : registry)
    pthread_rwlock_wrlock(&stripe.lock);
  for (kmp_local_region **p = &__kmp_local_mem_regions; *p;) {
    kmp_local_region *r = *p;
    if (r->device_num == device_num) {
      *p = r->next;
      __kmp_local_mem_free_region(r);
    } else {
      p = &r->next;
    }
  }
  // Prepend backwards, so that regions are tried in the caller's order.
  for (int i = num_regions - 1; i >= 0; --i) {
    const kmp_cpu_local_region_t &in = regions[i];
    auto *r = new (__kmp_allocate(sizeof(kmp_local_region))) kmp_local_region{};
    r->device_num = device_num;
    r->home_cpu = in.home_cpu;
    KMP_CPU_ALLOC(r->home_mask);
    KMP_CPU_ZERO(r->home_mask);
    KMP_CPU_SET(in.home_cpu, r->home_mask);
    r->shareable = in.shareable != 0;
    KMP_CPU_ALLOC(r->cpus);
    KMP_CPU_ZERO(r->cpus);
    for (int c = 0; c < in.num_cpus; ++c)
      KMP_CPU_SET(in.cpus[c], r->cpus);
    r->size = in.size & ~(KMP_LOCAL_MEM_UNIT - 1);
    r->acquire = in.acquire;
    r->ctx = in.ctx;
    r->next = __kmp_local_mem_regions;
    __kmp_local_mem_regions = r;
  }
  local_mem_active.store(__kmp_local_mem_regions != nullptr);
  for (auto &stripe : registry)
    pthread_rwlock_unlock(&stripe.lock);
  return KMP_CPU_DOMAIN_OK;
}

void __kmp_local_mem_atfork_child(void) {
  // Another thread of the parent may have held the lock. The child gets no
  // memory from the parent's regions, but it may free what it inherited, so
  // they stay known.
  for (auto &stripe : registry)
    stripe.lock = PTHREAD_RWLOCK_INITIALIZER;
  for (kmp_local_region *r = __kmp_local_mem_regions; r; r = r->next) {
    r->lock = PTHREAD_MUTEX_INITIALIZER;
    r->device_num = -1;
  }
}

void __kmp_local_mem_cleanup(void) {
  kmp_local_region *r = __kmp_local_mem_regions;
  __kmp_local_mem_regions = nullptr;
  local_mem_active.store(false);
  lowest.store(UINTPTR_MAX);
  highest.store(0);
  while (r) {
    kmp_local_region *next = r->next;
    // Like the rest of the parent's state, inherited regions are not freed.
    if (r->device_num >= 0)
      __kmp_local_mem_free_region(r);
    r = next;
  }
}

// True if every CPU of mask reaches the region fast.
static bool __kmp_local_mem_reached_by(const kmp_local_region *r,
                                       const kmp_affin_mask_t *mask) {
  int cpu;
  KMP_CPU_SET_ITERATE(cpu, mask) {
    if (KMP_CPU_ISSET(cpu, mask) && !KMP_CPU_ISSET(cpu, r->cpus))
      return false;
  }
  return true;
}

// Cut block b after size bytes; the rest becomes a free block.
static void __kmp_local_mem_split(kmp_local_region *r, kmp_local_block *b,
                                  size_t size) {
  if (b->size == size)
    return;
  kmp_local_block *rest = r->spare;
  if (rest)
    r->spare = nullptr;
  else
    rest = (kmp_local_block *)__kmp_allocate(sizeof(kmp_local_block));
  rest->offset = b->offset + size;
  rest->size = b->size - size;
  rest->next = b->next;
  b->size = size;
  b->next = rest;
}

// Join a free block with the one after it, if that is free too.
static void __kmp_local_mem_merge_next(kmp_local_region *r,
                                       kmp_local_block *b) {
  kmp_local_block *next = b->next;
  if (b->size_orig || !next || next->size_orig)
    return;
  b->size += next->size;
  b->next = next->next;
  if (r->spare)
    __kmp_free(next);
  else
    r->spare = next;
}

// First fit. Called with the lock held.
static void *__kmp_local_mem_take(kmp_local_region *r, size_t align,
                                  size_t size, kmp_allocator_t *pool) {
  if (size > r->size)
    return nullptr;
  size_t need = (size + KMP_LOCAL_MEM_UNIT - 1) & ~(KMP_LOCAL_MEM_UNIT - 1);
  char *base = r->base.load(std::memory_order_relaxed);
  if (!base) {
    if (r->retry_after && now_ms() < r->retry_after)
      return nullptr;
    base = (char *)r->acquire(r->ctx);
    if (!base) {
      // Another process may return the block. Avoid a vendor wait for
      // every allocation while it is occupied.
      r->retry_after = now_ms() + 250;
      return nullptr;
    }
    KMP_ASSERT2(((uintptr_t)base & (KMP_LOCAL_MEM_UNIT - 1)) == 0,
                "core-local memory is not aligned");
    r->head.size = r->size;
    include_range((uintptr_t)base, r->size);
    r->base.store(base, std::memory_order_release);
  }
  for (kmp_local_block *b = &r->head; b; b = b->next) {
    if (b->size_orig)
      continue;
    size_t addr = (size_t)base + b->offset;
    size_t pad = ((addr + align - 1) & ~(align - 1)) - addr;
    if (pad >= b->size || b->size - pad < need)
      continue;
    if (pad) {
      __kmp_local_mem_split(r, b, pad);
      b = b->next;
    }
    __kmp_local_mem_split(r, b, need);
    b->size_orig = size;
    b->pool = pool;
    return base + b->offset;
  }
  return nullptr;
}

// Core-local memory for a thread of a CPU domain: private to the thread, or
// shared by its team. nullptr if there is none, or not enough.
void *__kmp_local_mem_alloc(kmp_info_t *th, size_t align, size_t size,
                            kmp_allocator_t *al, bool shared) {
  struct kmp_cpu_domain *domain = th->th.th_domain;
  if (domain == nullptr || !local_mem_active.load(std::memory_order_acquire))
    return nullptr;
  // Compare the entire binding to the singleton mask. A thread that can
  // migrate within the domain cannot use one CPU's private memory.
  const kmp_affin_mask_t *binding = th->th.th_affin_mask;
  int cpu = shared ? -1 : binding->begin();
  int device_num = __kmp_cpu_domain_device_num(th);
  const kmp_affin_mask_t *mask = __kmp_cpu_domain_mask(domain);
  kmp_allocator_t *pool =
      al > kmp_max_mem_alloc && al->pool_size > 0 ? al : nullptr;
  if (align < KMP_LOCAL_MEM_UNIT)
    align = KMP_LOCAL_MEM_UNIT;

  if (pool) {
    if (size > pool->pool_size)
      return nullptr;
    // As for ordinary memory, reserve first and undo it on failure.
    kmp_uint64 used = KMP_TEST_THEN_ADD64((kmp_int64 *)&pool->pool_used, size);
    if (used > pool->pool_size - size) {
      KMP_TEST_THEN_ADD64((kmp_int64 *)&pool->pool_used, -(kmp_int64)size);
      return nullptr;
    }
  }
  void *ptr = nullptr;
  auto *lock = reader_lock(th->th.th_info.ds.ds_gtid);
  pthread_rwlock_rdlock(lock);
  for (kmp_local_region *r = __kmp_local_mem_regions; r && !ptr; r = r->next)
    if (r->device_num == device_num &&
        (shared ? r->shareable && __kmp_local_mem_reached_by(r, mask)
                : r->home_cpu == cpu && KMP_CPU_EQUAL(binding, r->home_mask))) {
      pthread_mutex_lock(&r->lock);
      ptr = __kmp_local_mem_take(r, align, size, pool);
      pthread_mutex_unlock(&r->lock);
    }
  pthread_rwlock_unlock(lock);
  if (pool && !ptr)
    KMP_TEST_THEN_ADD64((kmp_int64 *)&pool->pool_used, -(kmp_int64)size);
  return ptr;
}

// True if the calling thread's device has core-local memory.
bool __kmp_local_mem_present(kmp_info_t *th) {
  if (th->th.th_domain == nullptr ||
      !local_mem_active.load(std::memory_order_acquire))
    return false;
  int device_num = __kmp_cpu_domain_device_num(th);
  bool found = false;
  auto *lock = reader_lock(th->th.th_info.ds.ds_gtid);
  pthread_rwlock_rdlock(lock);
  for (kmp_local_region *r = __kmp_local_mem_regions; r && !found; r = r->next)
    found = r->device_num == device_num;
  pthread_rwlock_unlock(lock);
  return found;
}

// The size requested for a core-local block, or 0 if ptr is not in core-local
// memory. With release, the block is freed.
size_t __kmp_local_mem_lookup(int gtid, void *ptr, bool release) {
  uintptr_t addr = (uintptr_t)ptr;
  if (addr < lowest.load(std::memory_order_relaxed) ||
      addr >= highest.load(std::memory_order_relaxed))
    return 0;
  size_t size = 0;
  kmp_allocator_t *pool = nullptr;
  auto *lock = reader_lock(gtid);
  pthread_rwlock_rdlock(lock);
  for (kmp_local_region *r = __kmp_local_mem_regions; r; r = r->next) {
    char *base = r->base.load(std::memory_order_acquire);
    if (!base || addr - (uintptr_t)base >= r->size)
      continue;
    pthread_mutex_lock(&r->lock);
    kmp_local_block *prev = nullptr, *b = &r->head;
    while (b && base + b->offset != ptr) {
      prev = b;
      b = b->next;
    }
    KMP_ASSERT2(b && b->size_orig,
                "pointer is not an allocated core-local block");
    size = b->size_orig;
    if (release) {
      pool = b->pool;
      b->size_orig = 0;
      b->pool = nullptr;
      __kmp_local_mem_merge_next(r, b);
      if (prev)
        __kmp_local_mem_merge_next(r, prev);
    }
    pthread_mutex_unlock(&r->lock);
    break;
  }
  pthread_rwlock_unlock(lock);
  if (pool)
    KMP_TEST_THEN_ADD64((kmp_int64 *)&pool->pool_used, -(kmp_int64)size);
  return size;
}

#endif // KMP_CPU_DOMAINS_SUPPORTED

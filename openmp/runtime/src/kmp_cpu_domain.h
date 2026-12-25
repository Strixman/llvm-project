//===-- kmp_cpu_domain.h - Private CPU domain interface -----------*- C -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef KMP_CPU_DOMAIN_H
#define KMP_CPU_DOMAIN_H

#include <stddef.h>
#include <stdint.h>

// CPU domains, used by the offload host plugin for CPU-group devices. libomp
// returns one versioned function table; nothing else of the interface is a
// symbol of its own.
enum kmp_cpu_domain_result {
  KMP_CPU_DOMAIN_OK = 0,
  KMP_CPU_DOMAIN_UNSUPPORTED = 1, // not Linux, or affinity is not available
  KMP_CPU_DOMAIN_INVALID = 2, // bad arguments, or CPUs the caller cannot use
  KMP_CPU_DOMAIN_BUSY = 3, // caller is not a fresh root / not a domain root
  KMP_CPU_DOMAIN_NO_MEMORY = 5 // allocation failed
};
#define KMP_CPU_DOMAIN_INTERFACE_VERSION 1
// Core-local memory of a domain; see kmp_local_mem.cpp.
typedef struct kmp_cpu_local_region {
  size_t size;
  const int *cpus; // CPUs that reach the memory fast
  int num_cpus;
  int home_cpu; // the CPU whose threads get private memory from it
  // Non-zero if a team may share the memory. Programs may use atomic
  // operations on team memory, so they should work in it.
  int shareable;
  // Called on a domain thread. A failed acquisition can be retried. Returns
  // the mapped memory, or nullptr if it cannot be used.
  void *(*acquire)(void *ctx);
  void *ctx;
} kmp_cpu_local_region_t;
typedef struct kmp_cpu_domain_interface {
  uint32_t version; // KMP_CPU_DOMAIN_INTERFACE_VERSION
  uint32_t size; // sizeof(kmp_cpu_domain_interface_t)
  // This libomp's __kmpc_fork_call: a caller can check that the runtime it
  // found is the one that compiled code calls.
  void *fork_call;
  // On a host thread, before a device root is created: initializes libomp.
  // Helper threads remain lazy. BUSY on a domain thread.
  int (*prepare)(void);
  // Once, on a new root thread: checks the CPUs, binds the thread to them and
  // makes it the root of a domain for OpenMP device device_num. A CPU outside
  // the mask the process started with is accepted only if admitted[i] is
  // non-zero, i.e. a platform module admitted it; admitted may be null.
  int (*enter)(int device_num, const int *cpus, int num_cpus,
               const unsigned char *admitted);
  // On the domain root, once per target region: fresh initial-task state,
  // fn(arg) inside a taskgroup, fresh state again. BUSY if nested.
  int (*run)(void (*fn)(void *), void *arg);
  // The device number of the calling thread's domain, or -1.
  int (*thread_device_num)(void);
  // How long a waiting thread may spin before it sleeps, in microseconds,
  // from OMP_WAIT_POLICY and KMP_BLOCKTIME: 0 for passive, -1 for infinite.
  int (*wait_time_us)(void);
  // The stack size for new OpenMP threads (OMP_STACKSIZE), in bytes.
  size_t (*stack_size)(void);
  // After prepare: 1 if cpu is in the CPU set the process started with (the
  // set enter accepts without admission), else 0. One snapshot, taken before
  // libomp narrows or widens any mask, so a caller bound to one place still
  // gets the whole set.
  int (*cpu_allowed)(int cpu);
  // Set the core-local memory of a device's domain; num_regions 0 removes it.
  // The arrays are copied. Remove the regions before the memory goes away.
  int (*set_local_memory)(int device_num, const kmp_cpu_local_region_t *regions,
                          int num_regions);
} kmp_cpu_domain_interface_t;

#endif // KMP_CPU_DOMAIN_H

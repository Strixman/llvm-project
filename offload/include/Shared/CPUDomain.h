//===- CPUDomain.h - Private libomp CPU domain interface ---------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef OFFLOAD_SHARED_CPUDOMAIN_H
#define OFFLOAD_SHARED_CPUDOMAIN_H

#include <stddef.h>
#include <stdint.h>

// Keep in sync with kmp_cpu_domain_interface_t in libomp's kmp.h. A weak
// reference allows programs to continue using older host runtimes.
typedef struct kmp_cpu_domain_interface {
  uint32_t version;
  uint32_t size;
  void *fork_call;
  int (*prepare)(void);
  int (*enter)(int, const int *, int, const unsigned char *);
  int (*run)(void (*)(void *), void *);
  int (*thread_device_num)(void);
  int (*wait_time_us)(void);
  size_t (*stack_size)(void);
  int (*cpu_allowed)(int);
} kmp_cpu_domain_interface_t;

#if defined(__linux__) && defined(__ELF__)
#ifdef __cplusplus
extern "C" {
#endif
extern const kmp_cpu_domain_interface_t __kmpc_cpu_domain_interface
    __attribute__((weak, visibility("default")));
#ifdef __cplusplus
}
#endif
#endif

#ifdef __cplusplus
namespace llvm::offload {
static_assert(sizeof(kmp_cpu_domain_interface_t) == 8 + 8 * sizeof(void *));

inline const kmp_cpu_domain_interface_t *getCPUDomainInterface() {
#if defined(__linux__) && defined(__ELF__)
  const auto *Table = &__kmpc_cpu_domain_interface;
  if (Table && Table->version == 1 && Table->size >= sizeof(*Table))
    return Table;
#endif
  return nullptr;
}

inline int getCPUDomainDeviceNum() {
  const auto *Table = getCPUDomainInterface();
  return Table && Table->thread_device_num ? Table->thread_device_num() : -1;
}
} // namespace llvm::offload
#endif
#endif

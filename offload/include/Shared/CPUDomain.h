//===- CPUDomain.h - Private libomp CPU domain interface --------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef OFFLOAD_SHARED_CPUDOMAIN_H
#define OFFLOAD_SHARED_CPUDOMAIN_H

#include "kmp_cpu_domain.h"

#if defined(__linux__) && defined(__ELF__)
#ifdef __cplusplus
extern "C" {
#endif
extern const kmp_cpu_domain_interface_t *
__kmpc_get_cpu_domain_interface(uint32_t version)
    __attribute__((weak, visibility("default")));
#ifdef __cplusplus
}
#endif
#endif

#ifdef __cplusplus
namespace llvm::offload {
inline constexpr const char *CPUGroupsEnvVar = "LIBOMPTARGET_HOST_CPU_GROUPS";

static_assert(sizeof(kmp_cpu_domain_interface_t) == 8 + 9 * sizeof(void *));

/// libomp's table, or null. Its last entry, set_local_memory, was added later:
/// call it only if hasCPULocalMemory().
inline const kmp_cpu_domain_interface_t *getCPUDomainInterface() {
#if defined(__linux__) && defined(__ELF__)
  if (!__kmpc_get_cpu_domain_interface)
    return nullptr;
  const auto *Table =
      __kmpc_get_cpu_domain_interface(KMP_CPU_DOMAIN_INTERFACE_VERSION);
  if (Table && Table->version == KMP_CPU_DOMAIN_INTERFACE_VERSION &&
      Table->size >= offsetof(kmp_cpu_domain_interface_t, set_local_memory))
    return Table;
#endif
  return nullptr;
}

inline bool hasCPULocalMemory(const kmp_cpu_domain_interface_t &Table) {
  return Table.size >= sizeof(Table) && Table.set_local_memory;
}

inline int getCPUDomainDeviceNum() {
  static const auto *Table = getCPUDomainInterface();
  return Table && Table->thread_device_num ? Table->thread_device_num() : -1;
}
} // namespace llvm::offload
#endif
#endif

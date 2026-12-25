//===- CPUGroups.h - CPU groups of the host plugin --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// LIBOMPTARGET_HOST_CPU_GROUPS turns named sets of CPUs into devices of the
// host plugin. This file parses and validates the variable; nothing in it
// depends on a particular platform.
//
//===----------------------------------------------------------------------===//

#ifndef OFFLOAD_PLUGINS_HOST_CPUGROUPS_H
#define OFFLOAD_PLUGINS_HOST_CPUGROUPS_H

#include "Shared/CPUDomain.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <string>
#include <vector>

namespace llvm::offload::plugin::cpugroups {

/// The environment variable that defines the groups.
inline constexpr const char *GroupsEnvVar = CPUGroupsEnvVar;

/// One validated group: a name and the OS IDs of its CPUs, ascending.
struct CPUGroup {
  std::string Name;
  std::vector<int> CPUs;
  /// Per entry of CPUs: non-zero if a platform module admitted that CPU, that
  /// is, it is outside the CPU set the process started with.
  std::vector<unsigned char> Admitted;
};

/// Parse a Linux CPU list such as "0-3,8,10-11" into ascending, distinct OS
/// IDs. IDs must not exceed MaxID; that bound is checked before anything is
/// stored, so a huge ID never allocates. Errors name the offending token.
Expected<std::vector<int>> parseCPUList(StringRef List, int MaxID);

/// What the parser needs to know about the machine and the process.
struct CPUFacts {
  std::vector<int> Possible; ///< /sys/devices/system/cpu/possible
  std::vector<int> Online;   ///< /sys/devices/system/cpu/online
  /// True if the CPU is in the set the process started with.
  function_ref<bool(int)> StartupAllowed;
  /// CPUs a platform module admits beyond that set.
  std::vector<int> PlatformAdmitted;
};

/// Parse and validate the whole variable. On success every group is valid;
/// on failure no group is returned and the error names the bad token and the
/// rule it breaks.
Expected<std::vector<CPUGroup>> parseGroups(StringRef Value,
                                            const CPUFacts &Facts);

/// Read a sysfs CPU list file such as /sys/devices/system/cpu/possible.
Expected<std::vector<int>> readSysCPUList(const char *Path);

} // namespace llvm::offload::plugin::cpugroups

#endif // OFFLOAD_PLUGINS_HOST_CPUGROUPS_H

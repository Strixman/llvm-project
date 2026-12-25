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
} // namespace llvm::offload::plugin::cpugroups

#endif // OFFLOAD_PLUGINS_HOST_CPUGROUPPLATFORM_H

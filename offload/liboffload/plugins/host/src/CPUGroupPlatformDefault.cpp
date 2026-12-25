//===- CPUGroupPlatformDefault.cpp - Generic CPU group platform -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The generic platform: it admits no CPU beyond the start-up affinity, needs
// no preparation on a root thread and knows no extra ISA facts.
//
//===----------------------------------------------------------------------===//

#include "CPUGroupPlatform.h"

using namespace llvm;

namespace llvm::offload::plugin::cpugroups {
std::vector<int> platformAdmittedCPUs() { return {}; }
Error platformPrepareRootThread(const CPUGroup &) { return Error::success(); }
std::optional<unsigned> platformVectorBits(const CPUGroup &) {
  return std::nullopt;
}
std::vector<std::string> platformExtensions(const std::vector<int> &) {
  return {};
}
const char *platformName() { return "generic"; }

// No generic machine has such memory.
std::vector<LocalMemoryRegion> platformLocalMemory(const CPUGroup &) {
  return {};
}
CopyEngine *platformCopyEngine() { return nullptr; }
} // namespace llvm::offload::plugin::cpugroups

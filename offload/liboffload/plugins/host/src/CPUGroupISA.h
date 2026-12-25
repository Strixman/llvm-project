//===- CPUGroupISA.h - Image ISA admission for CPU groups -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// On RISC-V the CPUs of one machine can differ in extensions and vector
// length. An image is admitted for a group only if every CPU of the group and
// every CPU that may load it (the process's start-up set, where its load-time
// code runs) has what the image needs. The decision is separate from the
// probing so it can be tested on any host.
//
//===----------------------------------------------------------------------===//

#ifndef OFFLOAD_PLUGINS_HOST_CPUGROUPISA_H
#define OFFLOAD_PLUGINS_HOST_CPUGROUPISA_H

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Error.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace llvm::offload::plugin::cpugroups {

/// What the kernel reports for every CPU of a set through riscv_hwprobe:
/// RISCV_HWPROBE_KEY_BASE_BEHAVIOR and RISCV_HWPROBE_KEY_IMA_EXT_0. A key the
/// kernel does not know leaves its value at 0, that is, absent.
struct RISCVCPUSetISA {
  bool BaseIMA = false;
  uint64_t ImaExt0 = 0;
  /// Smallest VLEN in bits over the set, if known.
  std::optional<unsigned> VLen;
  /// Extensions the platform knows every CPU has and the kernel cannot report.
  std::vector<std::string> PlatformExtensions;
};

/// Extension names a set has, including those its reported extensions imply.
StringSet<> riscvExtensionNames(const RISCVCPUSetISA &ISA);

inline constexpr std::array<const char *, 7> MachineWideProperties = {
    "za64rs", "zic64b", "ziccamoa", "ziccif", "zicclsm", "ziccrse", "zicbop"};

/// Whether an extension states a property of the whole machine rather than of
/// one CPU; such extensions are accepted without a hwprobe key.
bool isMachineWideProperty(StringRef Name);

/// What an image needs, read from its ELF header and RISC-V attributes.
struct RISCVImageNeeds {
  std::vector<std::string> Extensions; ///< Without Zvl<N>b.
  unsigned MinVLen = 0;                ///< Largest Zvl<N>b, or 0.
};

/// Read what a RISC-V ELF image needs. HostFloatABI is the process's
/// EF_RISCV_FLOAT_ABI value; an image with another float ABI, the RVE flag,
/// or without an arch attribute is refused with an error.
Expected<RISCVImageNeeds> riscvImageNeeds(StringRef Image,
                                          unsigned HostFloatABI);

/// The refusal message for an image on group Name, or an empty string if
/// both the group's CPUs and the host CPUs that load it have what it needs.
std::string riscvAdmit(const RISCVImageNeeds &Needs, StringRef Name,
                       const RISCVCPUSetISA &Group, const RISCVCPUSetISA &Host);

/// The message for a group that lacks an extension the host CPUs report
/// (libraries the image uses resolved their IFUNCs on the host), or an empty
/// string.
std::string riscvGroupCoversHost(StringRef Name, const RISCVCPUSetISA &Group,
                                 const RISCVCPUSetISA &Host);

#if defined(__riscv) && defined(__linux__)
/// Read the vector length in bits on a vector-capable CPU, or zero when
/// vector state is disabled for this thread.
unsigned riscvCurrentVLen();
/// Ask the kernel what every CPU of CPUs has. VLen is left unknown.
Expected<RISCVCPUSetISA> riscvProbe(const std::vector<int> &CPUs);
/// The smallest vlenb over CPUs, read by a short-lived thread pinned to each
/// CPU, in bits. Only for CPUs this process may run on and that have V.
Expected<unsigned> riscvMinVLen(const std::vector<int> &CPUs);
#endif

} // namespace llvm::offload::plugin::cpugroups

#endif // OFFLOAD_PLUGINS_HOST_CPUGROUPISA_H

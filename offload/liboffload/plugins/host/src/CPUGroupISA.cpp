//===- CPUGroupISA.cpp - Image ISA admission for CPU groups -----*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CPUGroupISA.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Support/RISCVAttributeParser.h"
#include "llvm/Support/RISCVAttributes.h"
#include "llvm/TargetParser/RISCVISAInfo.h"
#include "llvm/TargetParser/SubtargetFeature.h"

#include <algorithm>
#include <iterator>

#if defined(__riscv) && defined(__linux__)
#include <cerrno>
#include <cstring>
#include <pthread.h>
#include <sched.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

using namespace llvm;
using namespace llvm::offload::plugin::cpugroups;

namespace {
/// RISCV_HWPROBE_KEY_IMA_EXT_0 bits (Linux uapi asm/hwprobe.h). Bits 0 to 2
/// (F and D, C, V) are handled separately because they imply other names.
constexpr struct {
  unsigned Bit;
  const char *Name;
} ImaExt0Names[] = {
    {3, "zba"},      {4, "zbb"},          {5, "zbs"},        {6, "zicboz"},
    {7, "zbc"},      {8, "zbkb"},         {9, "zbkc"},       {10, "zbkx"},
    {11, "zknd"},    {12, "zkne"},        {13, "zknh"},      {14, "zksed"},
    {15, "zksh"},    {16, "zkt"},         {17, "zvbb"},      {18, "zvbc"},
    {19, "zvkb"},    {20, "zvkg"},        {21, "zvkned"},    {22, "zvknha"},
    {23, "zvknhb"},  {24, "zvksed"},      {25, "zvksh"},     {26, "zvkt"},
    {27, "zfh"},     {28, "zfhmin"},      {29, "zihintntl"}, {30, "zvfh"},
    {31, "zvfhmin"}, {32, "zfa"},         {33, "ztso"},      {34, "zacas"},
    {35, "zicond"},  {36, "zihintpause"}, {37, "zve32x"},    {38, "zve32f"},
    {39, "zve64x"},  {40, "zve64f"},      {41, "zve64d"},    {42, "zimop"},
    {43, "zca"},     {44, "zcb"},         {45, "zcd"},       {46, "zcf"},
    {47, "zcmop"},   {48, "zawrs"},       {49, "supm"},      {50, "zicntr"},
    {51, "zihpm"},   {52, "zfbfmin"},     {53, "zvfbfmin"},  {54, "zvfbfwma"},
    {55, "zicbom"},  {56, "zaamo"},       {57, "zalrsc"},    {58, "zabha"},
};
} // namespace

StringSet<>
llvm::offload::plugin::cpugroups::riscvExtensionNames(const RISCVCPUSetISA &S) {
  StringSet<> Names;
  auto Add = [&](std::initializer_list<const char *> List) {
    for (const char *N : List)
      Names.insert(N);
  };
  // The base behaviour is rv64ima of user ISA 2.2, where Zicsr and Zifencei
  // were still part of I; M and A imply their subsets.
  if (S.BaseIMA)
    Add({"i", "m", "a", "zicsr", "zifencei", "zmmul", "zaamo", "zalrsc"});
  bool FD = S.ImaExt0 & (1ULL << 0);
  if (FD)
    Add({"f", "d"});
  if (S.ImaExt0 & (1ULL << 1)) {
    Add({"c", "zca"});
    if (FD)
      Add({"zcd"});
  }
  if (S.ImaExt0 & (1ULL << 2))
    Add({"v", "zve32x", "zve32f", "zve64x", "zve64f", "zve64d"});
  for (const auto &E : ImaExt0Names)
    if (S.ImaExt0 & (1ULL << E.Bit))
      Names.insert(E.Name);
  for (const std::string &E : S.PlatformExtensions)
    Names.insert(E);
  // LLVM also names an umbrella extension once all of its parts are present
  // (rv64gc_zba_zbb_zbs implies b), so a set has it when it has the parts.
  // Later entries may use earlier ones.
  static constexpr struct {
    const char *Name;
    std::initializer_list<const char *> Parts;
  } Umbrellas[] = {
      {"b", {"zba", "zbb", "zbs"}},
      {"zkn", {"zbkb", "zbkc", "zbkx", "zkne", "zknd", "zknh"}},
      {"zks", {"zbkb", "zbkc", "zbkx", "zksed", "zksh"}},
      {"zvkn", {"zvkned", "zvknhb", "zvkb", "zvkt"}},
      {"zvknc", {"zvkn", "zvbc"}},
      {"zvkng", {"zvkn", "zvkg"}},
      {"zvks", {"zvksed", "zvksh", "zvkb", "zvkt"}},
      {"zvksc", {"zvks", "zvbc"}},
      {"zvksg", {"zvks", "zvkg"}},
  };
  for (const auto &U : Umbrellas)
    if (all_of(U.Parts, [&](const char *P) { return Names.contains(P); }))
      Names.insert(U.Name);
  return Names;
}

bool llvm::offload::plugin::cpugroups::isMachineWideProperty(StringRef Name) {
  // Profile extensions that add no instructions but state properties of the
  // memory system and caches (reservation set and cache block size, AMOs,
  // instruction fetch atomicity, misaligned accesses, LR/SC progress), which
  // CPUs sharing one coherent memory have alike, and Zicbop, whose prefetches
  // are hints that run as no-ops without it. Distribution start files may carry
  // them into every image, even on kernels without a corresponding key.
  return llvm::is_contained(MachineWideProperties, Name);
}

static Error isaError(const Twine &Msg) {
  return createStringError(inconvertibleErrorCode(), Msg);
}

Expected<RISCVImageNeeds>
llvm::offload::plugin::cpugroups::riscvImageNeeds(StringRef Image,
                                                  unsigned HostFloatABI) {
  auto ObjOrErr = object::ObjectFile::createELFObjectFile(
      MemoryBufferRef(Image, "image"), /*InitContent=*/false);
  if (!ObjOrErr)
    return ObjOrErr.takeError();
  auto *Elf = dyn_cast<object::ELF64LEObjectFile>(ObjOrErr->get());
  if (!Elf)
    return isaError("image is not a 64-bit little-endian ELF file");
  if (Elf->getELFFile().getHeader().e_machine != ELF::EM_RISCV)
    return isaError("image is not a RISC-V ELF file");
  unsigned Flags = Elf->getPlatformFlags();
  if (Flags & ELF::EF_RISCV_RVE)
    return isaError("image uses the RVE base ISA");
  if ((Flags & ELF::EF_RISCV_FLOAT_ABI) != HostFloatABI)
    return isaError("image's float ABI differs from the host process's");

  // getFeatures() deliberately omits extensions unknown to LLVM. An
  // image may have been produced by a newer compiler, so recover those
  // names from the ELF attribute before checking CPU support.
  RISCVAttributeParser Attributes;
  auto Sections = Elf->getELFFile().sections();
  if (!Sections)
    return Sections.takeError();
  bool Found = false;
  for (const auto &Sec : *Sections) {
    if (Sec.sh_type != ELF::SHT_RISCV_ATTRIBUTES)
      continue;
    if (Found)
      return isaError("image has multiple RISC-V attribute sections");
    Found = true;
    auto Bytes = Elf->getELFFile().getSectionContents(Sec);
    if (!Bytes)
      return Bytes.takeError();
    if (Bytes->empty())
      return isaError("empty RISC-V attribute section");
    if (Error E = Attributes.parse(*Bytes, llvm::endianness::little))
      return std::move(E);
  }
  auto Arch = Attributes.getAttributeString(RISCVAttrs::ARCH);
  if (!Arch)
    return isaError("image has no RISC-V arch attribute");
  auto ISA = RISCVISAInfo::parseNormalizedArchString(*Arch);
  if (!ISA)
    return ISA.takeError();

  auto FeaturesOrErr = Elf->getFeatures();
  if (!FeaturesOrErr)
    return FeaturesOrErr.takeError();
  RISCVImageNeeds Needs;
  bool HasArch = false;
  for (StringRef F : FeaturesOrErr->getFeatures()) {
    if (!F.consume_front("+"))
      continue;
    if (F == "64bit") {
      HasArch = true;
      continue;
    }
    F.consume_front("experimental-");
    unsigned VLen = 0;
    if (F.starts_with("zvl") && F.ends_with("b") &&
        !F.drop_front(3).drop_back(1).getAsInteger(10, VLen)) {
      Needs.MinVLen = std::max(Needs.MinVLen, VLen);
      continue;
    }
    Needs.Extensions.push_back(F.lower());
  }
  // Without the arch attribute nothing says what the image needs; fail
  // closed rather than guess.
  if (!HasArch)
    return isaError("image has no RISC-V arch attribute, so its extensions "
                    "cannot be checked");
  for (const auto &Ext : (*ISA)->getExtensions())
    if (!RISCVISAInfo::isSupportedExtension(Ext.first))
      Needs.Extensions.push_back(Ext.first);
  if (Flags & ELF::EF_RISCV_TSO)
    Needs.Extensions.push_back("ztso");
  llvm::sort(Needs.Extensions);
  Needs.Extensions.erase(llvm::unique(Needs.Extensions),
                         Needs.Extensions.end());
  return Needs;
}

std::string llvm::offload::plugin::cpugroups::riscvAdmit(
    const RISCVImageNeeds &Needs, StringRef Name, const RISCVCPUSetISA &Group,
    const RISCVCPUSetISA &Host) {
  StringSet<> GroupNames = riscvExtensionNames(Group);
  StringSet<> HostNames = riscvExtensionNames(Host);
  std::string GroupLack = ("which CPUs of group '" + Name + "' lack").str();
  const std::string HostLack = "which the host CPUs that load it lack";
  for (const std::string &E : Needs.Extensions) {
    if (isMachineWideProperty(E))
      continue;
    if (!GroupNames.contains(E))
      return "image needs " + E + ", " + GroupLack;
    if (!HostNames.contains(E))
      return "image needs " + E + ", " + HostLack;
  }
  // A Zvl minimum is checked against the smaller of the known lengths; an
  // unknown length confirms only the lower bound of the advertised ISA.
  auto ProvenVLen = [](const RISCVCPUSetISA &Set, const StringSet<> &Names) {
    if (Set.VLen)
      return *Set.VLen;
    if (Names.contains("v"))
      return 128u;
    if (Names.contains("zve64x") || Names.contains("zve64f") ||
        Names.contains("zve64d"))
      return 64u;
    if (Names.contains("zve32x") || Names.contains("zve32f"))
      return 32u;
    return 0u;
  };
  if (Needs.MinVLen) {
    std::string Zvl = "zvl" + std::to_string(Needs.MinVLen) + "b";
    if (Needs.MinVLen > ProvenVLen(Group, GroupNames))
      return "image needs " + Zvl + ", " + GroupLack;
    if (Needs.MinVLen > ProvenVLen(Host, HostNames))
      return "image needs " + Zvl + ", " + HostLack;
  }
  return "";
}

std::string llvm::offload::plugin::cpugroups::riscvGroupCoversHost(
    StringRef Name, const RISCVCPUSetISA &Group, const RISCVCPUSetISA &Host) {
  StringSet<> GroupNames = riscvExtensionNames(Group);
  std::vector<std::string> Missing;
  for (const auto &E : riscvExtensionNames(Host))
    if (!GroupNames.contains(E.getKey()))
      Missing.push_back(E.getKey().str());
  // An IFUNC resolver may already have selected instructions associated
  // with a newer kernel bit, even if this runtime cannot name it yet.
  uint64_t Known = 7;
  for (const auto &E : ImaExt0Names)
    Known |= uint64_t(1) << E.Bit;
  uint64_t Unknown = Host.ImaExt0 & ~Group.ImaExt0 & ~Known;
  if (Unknown)
    Missing.push_back("IMA_EXT_0 mask 0x" + utohexstr(Unknown));
  if (Missing.empty())
    return "";
  llvm::sort(Missing);
  return ("CPUs of group '" + Name + "' lack " + join(Missing, ", ") +
          ", which the host CPUs report; libraries loaded on the host may "
          "already use it")
      .str();
}

#if defined(__riscv) && defined(__linux__)
#ifndef __NR_riscv_hwprobe
#define __NR_riscv_hwprobe 258
#endif

Expected<RISCVCPUSetISA>
llvm::offload::plugin::cpugroups::riscvProbe(const std::vector<int> &CPUs) {
  if (CPUs.empty())
    return isaError("riscv_hwprobe: empty CPU set");
  struct Pair {
    int64_t Key;
    uint64_t Value;
  } Pairs[] = {{3 /*BASE_BEHAVIOR*/, 0}, {4 /*IMA_EXT_0*/, 0}};
  size_t Size = CPU_ALLOC_SIZE(CPUs.back() + 1);
  cpu_set_t *Set = CPU_ALLOC(CPUs.back() + 1);
  if (!Set)
    return isaError("riscv_hwprobe: out of memory");
  CPU_ZERO_S(Size, Set);
  for (int CPU : CPUs)
    CPU_SET_S(CPU, Size, Set);
  long Rc = syscall(__NR_riscv_hwprobe, Pairs, 2, Size, Set, 0);
  int Err = errno;
  CPU_FREE(Set);
  if (Rc)
    return isaError(Twine("riscv_hwprobe failed: ") + strerror(Err));
  RISCVCPUSetISA ISA;
  // A key the kernel does not know comes back as -1, and counts as absent.
  ISA.BaseIMA = Pairs[0].Key == 3 && (Pairs[0].Value & 1);
  ISA.ImaExt0 = Pairs[1].Key == 4 ? Pairs[1].Value : 0;
  return ISA;
}

unsigned llvm::offload::plugin::cpugroups::riscvCurrentVLen() {
#ifdef PR_RISCV_V_GET_CONTROL
  // Linux can disable vector instructions for an individual thread.
  int Control = prctl(PR_RISCV_V_GET_CONTROL, 0, 0, 0, 0);
  if (Control >= 0 &&
      (Control & PR_RISCV_V_VSTATE_CTRL_CUR_MASK) == PR_RISCV_V_VSTATE_CTRL_OFF)
    return 0;
#endif
  unsigned long V;
  // vlenb is CSR 0xc22; spelled by number so the file needs no V in -march.
  asm volatile("csrr %0, 0xc22" : "=r"(V));
  return V * 8;
}

namespace {
struct VLenProbe {
  unsigned VLenB = 0;
};
void *readVLenB(void *Arg) {
  static_cast<VLenProbe *>(Arg)->VLenB = riscvCurrentVLen() / 8;
  return nullptr;
}
} // namespace

Expected<unsigned>
llvm::offload::plugin::cpugroups::riscvMinVLen(const std::vector<int> &CPUs) {
  unsigned Min = 0;
  for (int CPU : CPUs) {
    pthread_attr_t Attr;
    if (int Rc = pthread_attr_init(&Attr))
      return isaError(Twine("pthread_attr_init: ") + strerror(Rc));
    size_t Size = CPU_ALLOC_SIZE(CPU + 1);
    cpu_set_t *Set = CPU_ALLOC(CPU + 1);
    if (!Set) {
      pthread_attr_destroy(&Attr);
      return isaError("out of memory");
    }
    CPU_ZERO_S(Size, Set);
    CPU_SET_S(CPU, Size, Set);
    VLenProbe Probe;
    pthread_t Thread;
    int Rc = pthread_attr_setaffinity_np(&Attr, Size, Set);
    if (!Rc)
      Rc = pthread_create(&Thread, &Attr, readVLenB, &Probe);
    if (!Rc)
      Rc = pthread_join(Thread, nullptr);
    CPU_FREE(Set);
    pthread_attr_destroy(&Attr);
    if (Rc)
      return isaError("cannot read vlenb on CPU " + Twine(CPU) + ": " +
                      strerror(Rc));
    if (!Probe.VLenB)
      return isaError("vlenb is 0 on CPU " + Twine(CPU));
    unsigned Bits = Probe.VLenB * 8;
    Min = Min ? std::min(Min, Bits) : Bits;
  }
  return Min;
}
#endif

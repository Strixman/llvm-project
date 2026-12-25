//===- CPUGroupISATest.cpp - RISC-V image admission tests -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CPUGroupISA.h"
#include "llvm/ADT/StringExtras.h"

#include "llvm/Object/ELFTypes.h"
#include "gtest/gtest.h"
#include <cstring>

using namespace llvm;
using namespace llvm::offload::plugin::cpugroups;

namespace {

constexpr uint64_t FD = 1ULL << 0, C = 1ULL << 1, V = 1ULL << 2,
                   Zba = 1ULL << 3, Zbkb = 1ULL << 8, Zfh = 1ULL << 27;

RISCVCPUSetISA set(uint64_t Ext, std::optional<unsigned> VLen = std::nullopt) {
  return {true, Ext, VLen, {}};
}

TEST(RISCVExtensionNames, ImpliedNames) {
  auto Names = riscvExtensionNames(set(FD | C | V));
  for (const char *N :
       {"i", "m", "a", "zicsr", "zifencei", "zmmul", "zaamo", "zalrsc", "f",
        "d", "c", "zca", "zcd", "v", "zve32x", "zve64d"})
    EXPECT_TRUE(Names.contains(N)) << N;
  EXPECT_FALSE(Names.contains("zba"));
  EXPECT_FALSE(riscvExtensionNames(set(C)).contains("zcd"));
  // Umbrella names follow from all of their parts.
  constexpr uint64_t Zbb = 1ULL << 4, Zbs = 1ULL << 5;
  EXPECT_TRUE(riscvExtensionNames(set(Zba | Zbb | Zbs)).contains("b"));
  EXPECT_FALSE(riscvExtensionNames(set(Zba | Zbb)).contains("b"));
  // Without the base behaviour nothing is confirmed, not even I.
  EXPECT_TRUE(riscvExtensionNames({false, FD, std::nullopt, {}}).count("i") ==
              0);
}

// Build a small ELF image with a file-scope Tag_RISCV_arch. Exercise the
// actual reader even on hosts that cannot assemble RISC-V instructions.
static Expected<RISCVImageNeeds> readArch(StringRef Arch) {
  using ELFT = object::ELF64LE;
  ELFT::Ehdr Header{};
  memcpy(Header.e_ident, ELF::ElfMagic, 4);
  Header.e_ident[ELF::EI_CLASS] = ELF::ELFCLASS64;
  Header.e_ident[ELF::EI_DATA] = ELF::ELFDATA2LSB;
  Header.e_machine = ELF::EM_RISCV;
  Header.e_type = ELF::ET_DYN;
  Header.e_ehsize = sizeof(Header);
  Header.e_shoff = sizeof(Header);
  Header.e_shnum = 2;
  Header.e_shentsize = sizeof(ELFT::Shdr);
  ELFT::Shdr Sections[2]{};
  auto &Attrs = Sections[1];
  Attrs.sh_type = ELF::SHT_RISCV_ATTRIBUTES;
  Attrs.sh_offset = sizeof(Header) + sizeof(Sections);
  Attrs.sh_size = 18 + Arch.size();
  std::string Data(reinterpret_cast<const char *>(&Header), sizeof(Header));
  Data.append(reinterpret_cast<const char *>(Sections), sizeof(Sections));
  Data.push_back('A');
  auto Length = [&](unsigned N) {
    support::ulittle32_t Size(N);
    Data.append(reinterpret_cast<const char *>(&Size), sizeof(Size));
  };
  Length(17 + Arch.size());
  Data.append("riscv", 6);
  Data.push_back(1);
  Length(7 + Arch.size());
  Data.push_back(5);
  Data.append(Arch.data(), Arch.size());
  Data.push_back(0);
  return riscvImageNeeds(Data, ELF::EF_RISCV_FLOAT_ABI_SOFT);
}

TEST(RISCVAdmit, UnknownELFExtension) {
  auto Known = readArch("rv64i2p1_m2p0");
  ASSERT_TRUE(!!Known) << toString(Known.takeError());
  EXPECT_EQ(riscvAdmit(*Known, "g", set(0), set(0)), "");
  auto Needs = readArch("rv64i2p1_m2p0_xfoo1p0");
  ASSERT_TRUE(!!Needs) << toString(Needs.takeError());
  EXPECT_EQ(riscvAdmit(*Needs, "g", set(0), set(0)),
            "image needs xfoo, which CPUs of group 'g' lack");
}

TEST(RISCVAdmit, ExtensionsOfGroupAndHost) {
  RISCVImageNeeds Needs{{"c", "d", "f", "i", "m", "v", "zba"}, 128};
  RISCVCPUSetISA Full = set(FD | C | V | Zba, 256);
  EXPECT_EQ(riscvAdmit(Needs, "x", Full, Full), "");
  EXPECT_EQ(riscvAdmit(Needs, "x", set(FD | C | V, 256), Full),
            "image needs zba, which CPUs of group 'x' lack");
  EXPECT_EQ(riscvAdmit(Needs, "x", Full, set(FD | C | V, 256)),
            "image needs zba, which the host CPUs that load it lack");
  // An extension no hwprobe key reports is never confirmed.
  Needs.Extensions.push_back("xfoo");
  EXPECT_EQ(riscvAdmit(Needs, "x", Full, Full),
            "image needs xfoo, which CPUs of group 'x' lack");
}

TEST(RISCVAdmit, MachineWideProperties) {
  EXPECT_EQ(llvm::join(MachineWideProperties, ", "),
            "za64rs, zic64b, ziccamoa, ziccif, zicclsm, ziccrse, zicbop");
  // What distribution start files built for RVA23 add to every image.
  RISCVImageNeeds Needs{{"za64rs", "zic64b", "ziccamoa", "ziccif", "zicclsm",
                         "ziccrse", "zicbop", "i"},
                        0};
  EXPECT_EQ(riscvAdmit(Needs, "g", set(0), set(0)), "");
  // Only those: another extension without a key is still refused.
  Needs.Extensions.push_back("zicfilp");
  EXPECT_EQ(riscvAdmit(Needs, "g", set(0), set(0)),
            "image needs zicfilp, which CPUs of group 'g' lack");
}

TEST(RISCVAdmit, VectorLength) {
  RISCVImageNeeds Needs{{"v"}, 1024};
  EXPECT_EQ(riscvAdmit(Needs, "a", set(V, 1024), set(V, 256)),
            "image needs zvl1024b, which the host CPUs that load it lack");
  EXPECT_EQ(riscvAdmit(Needs, "x", set(V, 256), set(V, 1024)),
            "image needs zvl1024b, which CPUs of group 'x' lack");
  EXPECT_EQ(riscvAdmit(Needs, "a", set(V, 1024), set(V, 1024)), "");
  // An unknown length confirms only 128 bits.
  EXPECT_EQ(riscvAdmit({{"v"}, 128}, "g", set(V), set(V)), "");
  EXPECT_EQ(riscvAdmit({{"v"}, 256}, "g", set(V), set(V, 256)),
            "image needs zvl256b, which CPUs of group 'g' lack");
}

TEST(RISCVAdmit, PlatformExtensions) {
  // What only the platform knows counts like what the kernel reports, and is
  // likewise needed from the group and from the CPUs that load the image.
  RISCVCPUSetISA None = set(V), One = set(V), Both = set(V);
  One.PlatformExtensions = {"xsmtvdot"};
  Both.PlatformExtensions = {"xsmtvdot", "xsmtvdotii"};
  RISCVImageNeeds Needs{{"v", "xsmtvdot"}, 128};
  EXPECT_EQ(riscvAdmit(Needs, "a", Both, One), "");
  EXPECT_EQ(riscvAdmit(Needs, "x", One, One), "");
  EXPECT_EQ(riscvAdmit(Needs, "g", None, One),
            "image needs xsmtvdot, which CPUs of group 'g' lack");
  EXPECT_EQ(riscvAdmit(Needs, "a", Both, None),
            "image needs xsmtvdot, which the host CPUs that load it lack");
  Needs.Extensions = {"v", "xsmtvdotii"};
  EXPECT_EQ(riscvAdmit(Needs, "a", Both, One),
            "image needs xsmtvdotii, which the host CPUs that load it lack");
  EXPECT_EQ(riscvAdmit(Needs, "x", One, One),
            "image needs xsmtvdotii, which CPUs of group 'x' lack");
  EXPECT_EQ(riscvGroupCoversHost("a", Both, One), "");
  EXPECT_EQ(riscvGroupCoversHost("g", None, One),
            "CPUs of group 'g' lack xsmtvdot, which the host CPUs report; "
            "libraries loaded on the host may already use it");
}

TEST(RISCVAdmit, EmbeddedVectorFloors) {
  auto Zve32 = set(1ULL << 37);
  auto Zve64 = set((1ULL << 37) | (1ULL << 39));
  auto Full = set(V);
  auto Needs = readArch("rv64i2p1_zicsr2p0_zve32x1p0_zvl128b1p0");
  ASSERT_TRUE(!!Needs) << toString(Needs.takeError());
  EXPECT_EQ(Needs->MinVLen, 128u);
  EXPECT_FALSE(riscvAdmit(*Needs, "g", Zve32, Full).empty());
  EXPECT_FALSE(riscvAdmit(*Needs, "g", Full, Zve64).empty());
  Needs->MinVLen = 64;
  EXPECT_FALSE(riscvAdmit(*Needs, "g", Full, Zve32).empty());
  EXPECT_TRUE(riscvAdmit(*Needs, "g", Zve64, Full).empty());
  Needs->MinVLen = 32;
  EXPECT_TRUE(riscvAdmit(*Needs, "g", Zve32, Zve64).empty());
}

TEST(RISCVAdmit, UnnamedHostBits) {
  // Kernel support can grow before this runtime knows the names.
  EXPECT_FALSE(riscvGroupCoversHost("g", set(0), set(1ULL << 63)).empty());
  EXPECT_TRUE(riscvGroupCoversHost("g", set(1ULL << 63), set(0)).empty());
}

TEST(RISCVAdmit, GroupMustCoverHost) {
  EXPECT_EQ(riscvGroupCoversHost("g", set(FD | C | Zbkb), set(FD | C)), "");
  EXPECT_EQ(riscvGroupCoversHost("g", set(FD | C), set(FD | C | Zbkb | Zfh)),
            "CPUs of group 'g' lack zbkb, zfh, which the host CPUs report; "
            "libraries loaded on the host may already use it");
}

} // namespace

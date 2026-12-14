//===- CPUGroupISATest.cpp - RISC-V image admission tests -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CPUGroupISA.h"

#include "gtest/gtest.h"

using namespace llvm;
using namespace llvm::offload::plugin::cpugroups;

namespace {

constexpr uint64_t FD = 1ULL << 0, C = 1ULL << 1, V = 1ULL << 2,
                   Zba = 1ULL << 3, Zbkb = 1ULL << 8, Zfh = 1ULL << 27;

RISCVCPUSetISA set(uint64_t Ext, std::optional<unsigned> VLen = std::nullopt) {
  return {true, Ext, VLen};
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
  EXPECT_TRUE(riscvExtensionNames({false, FD, std::nullopt}).count("i") == 0);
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

TEST(RISCVAdmit, GroupMustCoverHost) {
  EXPECT_EQ(riscvGroupCoversHost("g", set(FD | C | Zbkb), set(FD | C)), "");
  EXPECT_EQ(riscvGroupCoversHost("g", set(FD | C), set(FD | C | Zbkb | Zfh)),
            "CPUs of group 'g' lack zbkb, zfh, which the host CPUs report; "
            "libraries loaded on the host may already use it");
}

} // namespace

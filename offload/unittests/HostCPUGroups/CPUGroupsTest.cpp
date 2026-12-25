//===- CPUGroupsTest.cpp - LIBOMPTARGET_HOST_CPU_GROUPS parser tests ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CPUGroups.h"

#include "gtest/gtest.h"

#include <algorithm>

using namespace llvm;
using namespace llvm::offload::plugin::cpugroups;

namespace {

std::vector<int> listOf(StringRef List, int MaxID) {
  auto CPUsOrErr = parseCPUList(List, MaxID);
  if (!CPUsOrErr) {
    consumeError(CPUsOrErr.takeError());
    return {-1};
  }
  return *CPUsOrErr;
}

std::string errorOf(StringRef Value, const CPUFacts &Facts) {
  auto GroupsOrErr = parseGroups(Value, Facts);
  if (GroupsOrErr)
    return "accepted";
  return toString(GroupsOrErr.takeError());
}

// A machine whose possible CPU IDs are sparse: 0, 1, 8, 9 and 64. Four of the
// five are online and the process started on 0, 1 and 8.
struct SparseMachine : ::testing::Test {
  static bool startedOn(int CPU) { return CPU == 0 || CPU == 1 || CPU == 8; }
  static bool startedOnAll(int) { return true; }
  CPUFacts Facts{{0, 1, 8, 9, 64}, {0, 1, 8, 64}, startedOn, {}};
};

TEST_F(SparseMachine, IDsAreCheckedAgainstThePossibleSetNotTheCount) {
  // Five CPUs are possible, so a count would wrongly refuse 8 and accept 4.
  Facts.StartupAllowed = startedOnAll;
  auto GroupsOrErr = parseGroups("a:0-1;b:8,64", Facts);
  ASSERT_TRUE(bool(GroupsOrErr)) << toString(GroupsOrErr.takeError());
  ASSERT_EQ(GroupsOrErr->size(), 2u);
  EXPECT_EQ((*GroupsOrErr)[1].CPUs, (std::vector<int>{8, 64}));
  EXPECT_NE(errorOf("a:4", Facts).find("CPU 4 of group 'a' is not a possible"),
            std::string::npos);
  EXPECT_NE(errorOf("a:65", Facts).find("not a CPU ID or range"),
            std::string::npos);
  // A range over a hole names the first missing ID.
  EXPECT_NE(
      errorOf("a:1-8", Facts).find("CPU 2 of group 'a' is not a possible"),
      std::string::npos);
}

TEST_F(SparseMachine, OfflineAndUnauthorizedCPUs) {
  EXPECT_NE(errorOf("a:9", Facts).find("CPU 9 of group 'a' is offline"),
            std::string::npos);
  EXPECT_NE(errorOf("a:64", Facts)
                .find("CPU 64 of group 'a' is not in the "
                      "CPU set this process started with"),
            std::string::npos);
  Facts.PlatformAdmitted = {64};
  auto GroupsOrErr = parseGroups("a:8;b:0,64", Facts);
  ASSERT_TRUE(bool(GroupsOrErr)) << toString(GroupsOrErr.takeError());
  EXPECT_EQ((*GroupsOrErr)[0].Admitted, (std::vector<unsigned char>{0}));
  EXPECT_EQ((*GroupsOrErr)[1].Admitted, (std::vector<unsigned char>{0, 1}));
  // Admitting one CPU does not let another in.
  EXPECT_NE(errorOf("a:1,9", Facts).find("CPU 9"), std::string::npos);
}

TEST(CPUList, Syntax) {
  EXPECT_EQ(listOf("0-3,8,10-11", 15),
            (std::vector<int>{0, 1, 2, 3, 8, 10, 11}));
  EXPECT_EQ(listOf("3,1", 15), (std::vector<int>{1, 3}));
  for (const char *Bad :
       {"",   ",",   "1,",  ",1",    "1,,2",  "3x",          "x",
        "-1", "1-",  "-",   "5-3",   "1-2-3", "+1",          " 1",
        "1 ", "0x1", "1,1", "0-2,2", "16",    "99999999999", "4294967296"})
    EXPECT_EQ(listOf(Bad, 15), std::vector<int>{-1}) << Bad;
}

TEST(CPUList, HugeIDsAreRefusedBeforeExpansion) {
  // Would expand to billions of entries if the bound came after expansion.
  EXPECT_EQ(listOf("0-2147483646", 1023), std::vector<int>{-1});
}

} // namespace

//===- LocalMemoryTest.cpp - Core-local memory of CPU groups --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Drives LocalMemory with a fake platform and a fake libomp. What happens at
// process exit is tested in death tests.
//
//===----------------------------------------------------------------------===//

#include "CPUGroupLocalMemory.h"
#include "CPUGroupRoot.h"

#include "gtest/gtest.h"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

using namespace llvm::offload::plugin::cpugroups;

namespace {

struct Fake {
  // What libomp was told last.
  int Device = -1, Sets = 0, SetResult = 0;
  std::vector<kmp_cpu_local_region_t> Table;
  // Per region.
  int Acquires[2] = {}, Releases[2] = {};
  bool Available[2] = {true, true};
  alignas(128) char Memory[2][256];

  LocalMemory::SetTy set() {
    return [this](int Num, const kmp_cpu_local_region_t *Regions, int N) {
      ++Sets;
      if (SetResult)
        return SetResult;
      Device = Num;
      if (N)
        Table.assign(Regions, Regions + N);
      else
        Table.clear();
      return 0;
    };
  }
  std::vector<LocalMemoryRegion> regions() {
    std::vector<LocalMemoryRegion> Regions;
    for (int I = 0; I < 2; ++I)
      Regions.push_back({sizeof(Memory[I]),
                         {4, 5},
                         4 + I,
                         /*Shareable=*/I == 1,
                         [this, I]() -> void * {
                           ++Acquires[I];
                           return Available[I] ? Memory[I] : nullptr;
                         },
                         [this, I] {
                           // libomp must have let go of the memory.
                           EXPECT_TRUE(Table.empty());
                           ++Releases[I];
                           fprintf(stderr, "released %d\n", I);
                         }});
    return Regions;
  }
  void *use(int I) { return Table[I].acquire(Table[I].ctx); }
};

TEST(LocalMemory, PublishesAndReleasesWhatWasAcquired) {
  Fake F;
  {
    LocalMemory M(F.regions(), F.set());
    EXPECT_TRUE(M.publish(7));
    EXPECT_EQ(F.Device, 7);
    ASSERT_EQ(F.Table.size(), 2u);
    EXPECT_EQ(F.Table[1].size, sizeof(F.Memory[1]));
    EXPECT_EQ(F.Table[1].home_cpu, 5);
    EXPECT_EQ(F.Table[0].shareable, 0);
    EXPECT_EQ(F.Table[1].shareable, 1);
    ASSERT_EQ(F.Table[1].num_cpus, 2);
    EXPECT_EQ(F.Table[1].cpus[0], 4);
    EXPECT_EQ(F.Acquires[0] + F.Acquires[1], 0); // not before it is used
    EXPECT_EQ(F.use(1), F.Memory[1]);
    M.retire();
    EXPECT_TRUE(F.Table.empty());
    M.retire();
  }
  EXPECT_EQ(F.Releases[0], 0);
  EXPECT_EQ(F.Releases[1], 1);
}

TEST(LocalMemory, IndependentBlocksAndConcurrentRetirement) {
  Fake F;
  std::mutex Lock;
  std::condition_variable Ready;
  int Arrivals = 0;
  auto Regions = F.regions();
  for (auto &R : Regions)
    R.Acquire = [&, Get = R.Acquire]() -> void * {
      std::unique_lock<std::mutex> Guard(Lock);
      ++Arrivals;
      Ready.notify_all();
      if (!Ready.wait_for(Guard, std::chrono::seconds(5),
                          [&] { return Arrivals == 2; }))
        return nullptr;
      return Get();
    };
  LocalMemory M(std::move(Regions), F.set());
  ASSERT_TRUE(M.publish(0));
  std::thread Worker([&] { EXPECT_EQ(F.use(0), F.Memory[0]); });
  EXPECT_EQ(F.use(1), F.Memory[1]);
  Worker.join();

  std::thread Other([&] { M.retire(); });
  M.retire();
  Other.join();
  EXPECT_TRUE(F.Table.empty());
  EXPECT_EQ(F.Sets, 2);
  EXPECT_EQ(F.Releases[0], 1);
  EXPECT_EQ(F.Releases[1], 1);
}

TEST(LocalMemory, UnavailableMemoryIsNotReleased) {
  Fake F;
  F.Available[0] = false;
  LocalMemory M(F.regions(), F.set());
  EXPECT_TRUE(M.publish(0));
  EXPECT_EQ(F.use(0), nullptr);
  M.retire();
  EXPECT_EQ(F.Acquires[0], 1);
  EXPECT_EQ(F.Releases[0], 0);
}

TEST(LocalMemory, NothingToOffer) {
  Fake F;
  LocalMemory M({}, F.set());
  EXPECT_TRUE(M.publish(0));
  M.retire();
  EXPECT_EQ(F.Sets, 0);
}

TEST(LocalMemory, LibompRefusesOrHasNoSupport) {
  Fake F;
  F.SetResult = 2;
  LocalMemory Refused(F.regions(), F.set());
  EXPECT_FALSE(Refused.publish(0));
  Refused.retire();
  EXPECT_EQ(F.Sets, 1);
  LocalMemory Old(F.regions(), nullptr);
  EXPECT_FALSE(Old.publish(0));
  Old.retire();
  EXPECT_EQ(F.Acquires[0] + F.Releases[0], 0);
}

// The objects outlive exit(), as those of an offload device do.
struct AtExit {
  Fake F;
  LocalMemory M{F.regions(), F.set()};
  bool Idle = true;
  AtExit() {
    M.setIfIdle([this](const std::function<void()> &Fn) {
      if (Idle)
        Fn();
      return Idle;
    });
    M.publish(0);
  }
};

TEST(LocalMemoryDeathTest, ReleasedAtExit) {
  testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_EXIT(
      {
        auto *T = new AtExit;
        T->F.use(0);
        exit(T->F.Releases[0]);
      },
      testing::ExitedWithCode(0), "released 0");
}

TEST(LocalMemoryDeathTest, NoFirstAcquisitionAfterExitHandler) {
  testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_EXIT(
      {
        static AtExit *Unused = new AtExit;
        atexit([] {
          bool Ok = !Unused->F.use(0) && !Unused->F.Acquires[0];
          fputs(Ok ? "closed" : "wrong", stderr);
        });
        auto *Used = new AtExit;
        Used->F.use(0);
        exit(0);
      },
      testing::ExitedWithCode(0), "closed");
}

TEST(LocalMemoryDeathTest, KeptAtExitWhileARegionRuns) {
  testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_EXIT(
      {
        static AtExit *T = new AtExit;
        // Runs after the release handler, which use() registers.
        atexit([] {
          // Too late to acquire more, and nothing to release.
          bool Ok = T->F.use(1) == nullptr && T->F.Acquires[1] == 0;
          T->M.retire();
          fputs(Ok && T->F.Releases[0] == 0 ? "kept" : "wrong", stderr);
        });
        T->F.use(0);
        T->Idle = false;
        exit(0);
      },
      testing::ExitedWithCode(0), "kept");
}

TEST(LocalMemoryDeathTest, ForkChildReleasesNothing) {
  testing::FLAGS_gtest_death_test_style = "threadsafe";
  EXPECT_EXIT(
      {
        static AtExit *T = new AtExit;
        atexit([] { fputs(T->F.Releases[0] == 0 ? "kept" : "wrong", stderr); });
        T->F.use(0);
        GroupRoot::enterForkChild();
        exit(0);
      },
      testing::ExitedWithCode(0), "kept");
}

} // namespace

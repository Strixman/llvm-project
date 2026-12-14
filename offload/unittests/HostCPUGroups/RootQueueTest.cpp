//===- RootQueueTest.cpp - CPU-group device root protocol tests -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Drives GroupRoot with a fake CPU-domain table and forces interleavings
// through its hooks. Also built with -fsanitize=thread on x86-64.
//
//===----------------------------------------------------------------------===//

#include "CPUGroupRoot.h"

#include "gtest/gtest.h"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace llvm::offload::plugin::cpugroups;
using namespace std::chrono_literals;

namespace {

// The device number of the domain the calling thread entered, as libomp's
// thread_device_num would report it.
thread_local int FakeDomain = -1;

// A latch a hook can wait on with a time limit, so a broken protocol fails
// the test instead of hanging it.
struct Latch {
  std::mutex M;
  std::condition_variable CV;
  bool Open = false;
  void open() {
    std::lock_guard<std::mutex> G(M);
    Open = true;
    CV.notify_all();
  }
  bool wait(std::chrono::milliseconds Limit = 10s) {
    std::unique_lock<std::mutex> G(M);
    return CV.wait_for(G, Limit, [&] { return Open; });
  }
};

struct Fake {
  CPUGroup Group{"g", {0}, {0}};
  std::atomic<int> Creates{0}, Enters{0}, Runs{0}, Lookups{0};
  int EnterResult = 0, CreateError = 0, WaitUs = 0;
  int Device = 3, Num = 5, Initial = 5;
  const char *Back = "uid";
  bool NoLookup = false;
  std::function<void(RootStep)> Hook;

  RootOps ops() {
    RootOps Ops;
    Ops.Prepare = [] { return 0; };
    Ops.Enter = [this](int N, const int *, int, const unsigned char *) {
      ++Enters;
      if (EnterResult)
        return EnterResult;
      FakeDomain = N;
      return 0;
    };
    Ops.Run = [this](void (*Fn)(void *), void *Arg) {
      ++Runs;
      Fn(Arg);
      return 0;
    };
    Ops.ThreadDeviceNum = [] { return FakeDomain; };
    Ops.WaitTimeUs = [this] { return WaitUs; };
    Ops.StackSize = [] { return size_t(1) << 16; };
    if (!NoLookup) {
      Ops.DeviceFromUid = [this](const char *) {
        ++Lookups;
        return Device;
      };
      Ops.UidFromDevice = [this](int N) {
        return N == Device ? Back : nullptr;
      };
      Ops.NumDevices = [this] { return Num; };
      Ops.InitialDevice = [this] { return Initial; };
    }
    Ops.CreateThread = [this](pthread_t *T, const pthread_attr_t *A,
                              void *(*F)(void *), void *Arg) {
      ++Creates;
      return CreateError ? CreateError : pthread_create(T, A, F, Arg);
    };
    Ops.Hook = [this](RootStep S) {
      if (Hook)
        Hook(S);
    };
    return Ops;
  }
};

std::atomic<int> OnRoot{0};
void work(void **) { OnRoot += FakeDomain >= 0; }
void recordRoot(void **Args) { *static_cast<int *>(Args[0]) = FakeDomain; }

TEST(RootQueue, RunsOnTheRootAndStops) {
  Fake F;
  GroupRoot R(F.Group, "uid", F.ops());
  int Seen = -1;
  void *Args[] = {&Seen};
  EXPECT_EQ(R.launch(recordRoot, Args), "");
  EXPECT_EQ(Seen, 3); // ran on the root, which entered device 3
  EXPECT_EQ(FakeDomain, -1);
  EXPECT_EQ(R.deviceNum(), 3);
  EXPECT_EQ(R.state(), GroupRoot::State::Ready);
  EXPECT_TRUE(R.stop());
  EXPECT_EQ(R.state(), GroupRoot::State::Stopped);
  EXPECT_NE(R.launch(work, nullptr), "");
}

TEST(RootQueue, OneStarterForConcurrentFirstLaunches) {
  Fake F;
  GroupRoot R(F.Group, "uid", F.ops());
  std::vector<std::thread> T;
  std::atomic<int> Ok{0};
  Latch Go;
  for (int I = 0; I < 8; ++I)
    T.emplace_back([&] {
      Go.wait();
      Ok += R.launch(work, nullptr).empty();
    });
  Go.open();
  for (auto &Th : T)
    Th.join();
  EXPECT_EQ(Ok, 8);
  EXPECT_EQ(F.Creates, 1);
  EXPECT_EQ(F.Enters, 1);
  EXPECT_EQ(F.Runs, 8);
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, FailedIsFinalAndKeepsItsMessage) {
  Fake F;
  F.EnterResult = 2;
  GroupRoot R(F.Group, "uid", F.ops());
  std::string First = R.launch(work, nullptr);
  EXPECT_NE(First.find("could not bind its root to CPUs 0 (error 2)"),
            std::string::npos)
      << First;
  EXPECT_EQ(R.launch(work, nullptr), First);
  EXPECT_EQ(R.state(), GroupRoot::State::Failed);
  EXPECT_EQ(F.Creates, 1);
  EXPECT_EQ(F.Runs, 0);
  EXPECT_TRUE(R.stop()); // joins the root that returned
}

TEST(RootQueue, CreateFailureFailsTheDevice) {
  Fake F;
  F.CreateError = EAGAIN;
  GroupRoot R(F.Group, "uid", F.ops());
  std::string Msg = R.launch(work, nullptr);
  EXPECT_NE(Msg.find(strerror(EAGAIN)), std::string::npos) << Msg;
  EXPECT_EQ(R.launch(work, nullptr), Msg);
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, LookupAnswersAreChecked) {
  auto Try = [](auto Change) {
    Fake F;
    Change(F);
    GroupRoot R(F.Group, "uid", F.ops());
    std::string Msg = R.launch(work, nullptr);
    EXPECT_TRUE(R.stop());
    EXPECT_EQ(F.Creates, 0);
    return Msg;
  };
  // libomp's forwarding copy of the lookup can answer the initial device.
  EXPECT_NE(Try([](Fake &F) { F.Device = F.Initial; }), "");
  EXPECT_NE(Try([](Fake &F) { F.Device = -1; }), "");
  EXPECT_NE(Try([](Fake &F) { F.Device = F.Num; }), "");
  EXPECT_NE(Try([](Fake &F) { F.Back = "other"; }).find("not uid"),
            std::string::npos);
  EXPECT_NE(Try([](Fake &F) { F.NoLookup = true; }).find("not available"),
            std::string::npos);
}

TEST(RootQueue, ReadyNeverPrecedesTheRecordedHandle) {
  Fake F;
  GroupRoot *Root = nullptr;
  std::atomic<bool> SawReadyEarly{false};
  F.Hook = [&](RootStep S) {
    if (S != RootStep::StarterRecords)
      return;
    // Give the root time to report; it must not publish Ready alone.
    std::this_thread::sleep_for(50ms);
    SawReadyEarly = Root->state() != GroupRoot::State::Starting;
  };
  GroupRoot R(F.Group, "uid", F.ops());
  Root = &R;
  EXPECT_EQ(R.launch(work, nullptr), "");
  EXPECT_FALSE(SawReadyEarly);
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, StopperWaitsForStartingAfterTheRootReturned) {
  Fake F;
  F.EnterResult = 2; // the root returns at once
  Latch StopStarted;
  std::atomic<bool> StopperReturned{false}, ReturnedEarly{false};
  F.Hook = [&](RootStep S) {
    if (S == RootStep::StopClosed)
      StopStarted.open();
    if (S == RootStep::StarterRecords) {
      EXPECT_TRUE(StopStarted.wait());
      std::this_thread::sleep_for(50ms);
      ReturnedEarly = StopperReturned.load();
    }
  };
  GroupRoot R(F.Group, "uid", F.ops());
  std::thread Launcher([&] { EXPECT_NE(R.launch(work, nullptr), ""); });
  while (F.Creates == 0)
    std::this_thread::yield();
  std::thread Stopper([&] {
    EXPECT_TRUE(R.stop());
    StopperReturned = true;
  });
  Launcher.join();
  Stopper.join();
  EXPECT_FALSE(ReturnedEarly);
}

TEST(RootQueue, BlockedLookupDuringStop) {
  Fake F;
  Latch InLookup, Release;
  F.Hook = [&](RootStep S) {
    if (S == RootStep::LookupStart) {
      InLookup.open();
      EXPECT_TRUE(Release.wait());
    }
  };
  auto *R = new GroupRoot(F.Group, "uid", F.ops());
  std::string Msg;
  std::thread Caller([&] { Msg = R->launch(work, nullptr); });
  ASSERT_TRUE(InLookup.wait());
  std::atomic<bool> Stopped{false};
  std::thread Stopper([&] {
    EXPECT_TRUE(R->stop());
    Stopped = true;
  });
  std::this_thread::sleep_for(50ms);
  // The caller is counted: teardown must wait for it.
  EXPECT_FALSE(Stopped);
  Release.open();
  Caller.join();
  Stopper.join();
  EXPECT_NE(Msg.find("shutting down"), std::string::npos) << Msg;
  EXPECT_EQ(F.Creates, 0);
  delete R; // destroys the mutex only now that no caller is inside
}

TEST(RootQueue, RefusedCallerAndLateStarter) {
  Fake F;
  auto *R = new GroupRoot(F.Group, "uid", F.ops());
  EXPECT_TRUE(R->stop());
  EXPECT_NE(R->launch(work, nullptr).find("shutting down"), std::string::npos);
  delete R;
  // A starter that is still creating the root when the stop arrives.
  Fake G;
  Latch Created, Continue;
  G.Hook = [&](RootStep S) {
    if (S == RootStep::Created) {
      Created.open();
      EXPECT_TRUE(Continue.wait());
    }
  };
  R = new GroupRoot(G.Group, "uid", G.ops());
  std::string Msg;
  std::thread Caller([&] { Msg = R->launch(work, nullptr); });
  ASSERT_TRUE(Created.wait());
  std::thread Stopper([&] { EXPECT_TRUE(R->stop()); });
  std::this_thread::sleep_for(20ms);
  Continue.open();
  Caller.join();
  Stopper.join();
  EXPECT_NE(Msg.find("shutting down"), std::string::npos) << Msg;
  delete R;
}

TEST(RootQueue, StopDrainsAcceptedJobs) {
  Fake F;
  Latch Running, Release;
  std::atomic<int> Submitted{0};
  F.Hook = [&](RootStep S) {
    if (S == RootStep::Submitted)
      ++Submitted;
  };
  GroupRoot R(F.Group, "uid", F.ops());
  static Latch *Gate;
  static Latch *Started;
  Gate = &Release;
  Started = &Running;
  // One job holds the root; three more are accepted behind it.
  std::vector<std::thread> T;
  T.emplace_back([&] {
    EXPECT_EQ(R.launch(
                  [](void **) {
                    Started->open();
                    EXPECT_TRUE(Gate->wait());
                  },
                  nullptr),
              "");
  });
  ASSERT_TRUE(Running.wait());
  for (int I = 0; I < 3; ++I)
    T.emplace_back([&] { EXPECT_EQ(R.launch(work, nullptr), ""); });
  while (Submitted < 4)
    std::this_thread::yield();
  std::atomic<bool> Stopped{false};
  std::thread Stopper([&] {
    EXPECT_TRUE(R.stop());
    Stopped = true;
  });
  std::this_thread::sleep_for(50ms);
  EXPECT_FALSE(Stopped);
  Release.open();
  for (auto &Th : T)
    Th.join();
  Stopper.join();
  EXPECT_EQ(F.Runs, 4); // every accepted job ran before the stop finished
}

TEST(RootQueue, SubmitterMayDestroyItsJobAfterDone) {
  Fake F;
  F.Hook = [](RootStep S) {
    if (S == RootStep::DoneStored)
      std::this_thread::yield();
  };
  GroupRoot R(F.Group, "uid", F.ops());
  std::vector<std::thread> T;
  for (int I = 0; I < 2; ++I)
    T.emplace_back([&] {
      for (int J = 0; J < 1000; ++J)
        EXPECT_EQ(R.launch(work, nullptr), "");
    });
  for (auto &Th : T)
    Th.join();
  EXPECT_EQ(F.Runs, 2000);
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, ConcurrentStopsWaitForOneJoin) {
  Fake F;
  Latch Joining, Release, SecondClosed, SecondReturned;
  std::atomic<int> Joins{0}, Stops{0};
  F.Hook = [&](RootStep S) {
    if (S == RootStep::StopClosed && ++Stops == 2)
      SecondClosed.open();
    if (S == RootStep::StopJoining) {
      ++Joins;
      Joining.open();
      EXPECT_TRUE(Release.wait());
    }
  };
  GroupRoot R(F.Group, "uid", F.ops());
  EXPECT_EQ(R.launch(work, nullptr), "");
  std::thread First([&] { EXPECT_TRUE(R.stop()); });
  EXPECT_TRUE(Joining.wait());
  std::thread Second([&] {
    EXPECT_TRUE(R.stop());
    SecondReturned.open();
  });
  EXPECT_TRUE(SecondClosed.wait());
  EXPECT_FALSE(SecondReturned.wait(100ms));
  Release.open();
  First.join();
  Second.join();
  EXPECT_EQ(Joins, 1);
}

TEST(RootQueue, UnrepresentableStackSize) {
  Fake F;
  auto Ops = F.ops();
  Ops.StackSize = [] { return SIZE_MAX; };
  GroupRoot R(F.Group, "uid", std::move(Ops));
  EXPECT_NE(R.launch(work, nullptr).find("overflow"), std::string::npos);
  EXPECT_EQ(F.Creates, 0);
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, ErrorsAfterCreationPreventSubmission) {
  for (int Failure = 0; Failure < 3; ++Failure) {
    Fake F;
    auto Ops = F.ops();
    auto Creator = pthread_self();
    Ops.RestoreMask = [&](const sigset_t *Mask) {
      int Rc = pthread_sigmask(SIG_SETMASK, Mask, nullptr);
      bool InCreator = pthread_equal(Creator, pthread_self());
      return Failure == (InCreator ? 0 : 1) ? EINVAL : Rc;
    };
    Ops.DestroyAttr = [&](pthread_attr_t *Attr) {
      int Rc = pthread_attr_destroy(Attr);
      return Failure == 2 ? EINVAL : Rc;
    };
    GroupRoot R(F.Group, "uid", std::move(Ops));
    std::string Msg = R.launch(work, nullptr);
    EXPECT_NE(
        Msg.find(Failure == 2 ? "pthread_attr_destroy" : "pthread_sigmask"),
        std::string::npos);
    EXPECT_NE(Msg.find(strerror(EINVAL)), std::string::npos);
    EXPECT_EQ(R.launch(work, nullptr), Msg);
    EXPECT_EQ(F.Runs, 0);
    EXPECT_EQ(F.Creates, 1);
    EXPECT_TRUE(R.stop());
  }
}

TEST(RootQueue, WaitPolicies) {
  for (int Us : {0, 200, -1}) {
    Fake F;
    F.WaitUs = Us;
    GroupRoot R(F.Group, "uid", F.ops());
    for (int I = 0; I < 100; ++I)
      EXPECT_EQ(R.launch(work, nullptr), "") << Us;
    EXPECT_TRUE(R.stop());
  }
}

TEST(RootQueue, GroupThreadNeverJoins) {
  Fake F;
  // Leaked on purpose: a root abandoned by a stop from a group thread keeps
  // its state, as at process exit.
  auto *R = new GroupRoot(F.Group, "uid", F.ops());
  static GroupRoot *Root;
  static int StopResult;
  Root = R;
  StopResult = -1;
  EXPECT_EQ(R->launch([](void **) { StopResult = Root->stop(); }, nullptr), "");
  EXPECT_EQ(StopResult, 0);
}

TEST(RootQueue, ForkChildRefusesBeforeAnyLock) {
  Fake F;
  GroupRoot R(F.Group, "uid", F.ops());
  EXPECT_EQ(R.launch(work, nullptr), "");
  pid_t Pid = fork();
  ASSERT_GE(Pid, 0);
  if (Pid == 0) {
    GroupRoot::enterForkChild();
    std::string Msg = R.launch(work, nullptr);
    _exit(Msg.find("child process before exec") == std::string::npos ? 1 : 0);
  }
  int Status;
  ASSERT_EQ(waitpid(Pid, &Status, 0), Pid);
  EXPECT_TRUE(WIFEXITED(Status) && WEXITSTATUS(Status) == 0);
  EXPECT_FALSE(GroupRoot::inForkChild());
  EXPECT_EQ(R.launch(work, nullptr), "");
  EXPECT_TRUE(R.stop());
}

} // namespace

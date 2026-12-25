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
    Ops.Hook = Hook;
    return Ops;
  }
};

struct TestRoot : GroupRoot {
  using GroupRoot::GroupRoot;
  using GroupRoot::launch;
  uint64_t Image = registerImage();
  std::string launch(void (*Func)(void **), void **Args) {
    return GroupRoot::launch(Func, Args, Image);
  }
};

std::atomic<int> OnRoot{0};
void work(void **) { OnRoot += FakeDomain >= 0; }
void recordRoot(void **Args) { *static_cast<int *>(Args[0]) = FakeDomain; }

TEST(RootQueue, RunsOnTheRootAndStops) {
  Fake F;
  TestRoot R(F.Group, "uid", F.ops());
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
  TestRoot R(F.Group, "uid", F.ops());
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
  TestRoot R(F.Group, "uid", F.ops());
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
  TestRoot R(F.Group, "uid", F.ops());
  std::string Msg = R.launch(work, nullptr);
  EXPECT_NE(Msg.find(strerror(EAGAIN)), std::string::npos) << Msg;
  EXPECT_EQ(R.launch(work, nullptr), Msg);
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, LookupAnswersAreChecked) {
  auto Try = [](auto Change) {
    Fake F;
    Change(F);
    TestRoot R(F.Group, "uid", F.ops());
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
  Latch Reported;
  std::atomic<bool> SawReadyEarly{false};
  F.Hook = [&](RootStep S) {
    if (S == RootStep::RootReported)
      Reported.open();
    if (S != RootStep::StarterRecords)
      return;
    EXPECT_TRUE(Reported.wait());
    SawReadyEarly = Root->state() != GroupRoot::State::Starting;
  };
  TestRoot R(F.Group, "uid", F.ops());
  Root = &R;
  EXPECT_EQ(R.launch(work, nullptr), "");
  EXPECT_FALSE(SawReadyEarly);
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, StopperWaitsForStartingAfterTheRootReturned) {
  Fake F;
  F.EnterResult = 2; // the root returns at once
  Latch StopStarted, Reported;
  std::atomic<bool> StopperReturned{false}, ReturnedEarly{false};
  F.Hook = [&](RootStep S) {
    if (S == RootStep::RootReported)
      Reported.open();
    if (S == RootStep::StopClosed)
      StopStarted.open();
    if (S == RootStep::StarterRecords) {
      EXPECT_TRUE(Reported.wait());
      EXPECT_TRUE(StopStarted.wait());
      std::this_thread::sleep_for(50ms);
      ReturnedEarly = StopperReturned.load();
    }
  };
  TestRoot R(F.Group, "uid", F.ops());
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
  auto *R = new TestRoot(F.Group, "uid", F.ops());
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
  auto *R = new TestRoot(F.Group, "uid", F.ops());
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
  R = new TestRoot(G.Group, "uid", G.ops());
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
  TestRoot R(F.Group, "uid", F.ops());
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

TEST(RootQueue, AsyncCopyKernelCopyAndUnload) {
  Fake F;
  TestRoot R(F.Group, "uid", F.ops());
  GroupRoot::Stream First, Second;
  Latch Entered, Release;
  int Value = 0;
  ASSERT_TRUE(R.enqueue(First, [&] { Value = 7; }).empty());
  auto Copy = First.Last.load();
  ASSERT_TRUE(R.enqueue(
                   First,
                   [&] {
                     Entered.open();
                     EXPECT_TRUE(Release.wait());
                     ++Value;
                   },
                   R.Image)
                  .empty());
  ASSERT_TRUE(Entered.wait());
  EXPECT_TRUE(R.complete(Copy));
  EXPECT_FALSE(R.complete(First.Last));
  ASSERT_TRUE(R.enqueue(Second, [&] { Value *= 2; }).empty());
  EXPECT_FALSE(R.complete(Second.Last));
  Release.open();
  EXPECT_TRUE(R.unloadImage(R.Image));
  R.wait(Second.Last);
  EXPECT_EQ(Value, 16);
  EXPECT_EQ(F.Runs, 1);
  EXPECT_FALSE(R.enqueue(First, [] {}, R.Image).empty());
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, BurstPreservesOrderAndPublishesResults) {
  Fake F;
  TestRoot R(F.Group, "uid", F.ops());
  GroupRoot::Stream Q;
  Latch Entered, Release;
  int Next = 0;
  ASSERT_TRUE(R.enqueue(Q, [&] {
                 Entered.open();
                 EXPECT_TRUE(Release.wait());
               }).empty());
  EXPECT_TRUE(Entered.wait());
  // Fill the ring and go on past it while the root is running. Alternate copies
  // and kernels, then wait using the synchronous path on the same FIFO.
  for (int I = 0; I < 512; ++I)
    EXPECT_TRUE(R.enqueue(
                     Q, [&, I] { EXPECT_EQ(Next++, I); }, I % 2 ? R.Image : 0)
                    .empty());
  EXPECT_FALSE(R.complete(Q.Last));
  Release.open();
  int Device = -1;
  void *Args[] = {&Device};
  EXPECT_EQ(R.launch(recordRoot, Args), "");
  EXPECT_EQ(Device, F.Device);
  EXPECT_EQ(Next, 512);
  EXPECT_EQ(F.Runs, 257);
  EXPECT_TRUE(R.complete(Q.Last));
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, ConcurrentBurstsKeepEachOrder) {
  // Several queues submit far more than the root can hold at once and wait at
  // different points, while the root spins or sleeps between jobs.
  for (int Us : {0, 200}) {
    Fake F;
    F.WaitUs = Us;
    TestRoot R(F.Group, "uid", F.ops());
    std::vector<std::thread> T;
    std::atomic<int> Total{0};
    for (int I = 0; I < 4; ++I)
      T.emplace_back([&, I] {
        GroupRoot::Stream Q;
        int Next = 0;
        bool Ordered = true;
        for (int J = 0; J < 2000; ++J) {
          EXPECT_EQ(R.enqueue(
                        Q,
                        [&, J] {
                          Ordered &= Next++ == J;
                          ++Total;
                        },
                        J % 2 ? R.Image : 0),
                    "");
          if (J % (50 << I) == 0) {
            R.wait(Q.Last);
            EXPECT_EQ(Next, J + 1);
          }
        }
        R.wait(Q.Last);
        EXPECT_TRUE(Ordered);
        EXPECT_EQ(Next, 2000);
      });
    for (auto &Th : T)
      Th.join();
    EXPECT_EQ(Total, 8000);
    EXPECT_EQ(F.Runs, 4000);
    EXPECT_TRUE(R.stop());
  }
}

TEST(RootQueue, PublishErrorsToTheRightCaller) {
  Fake F;
  RootOps Ops = F.ops();
  Ops.Run = [](void (*)(void *), void *) { return 73; };
  TestRoot R(F.Group, "uid", std::move(Ops));
  GroupRoot::Stream Q;
  ASSERT_TRUE(R.enqueue(Q, [] {}, R.Image).empty());
  R.wait(Q.Last);
  EXPECT_EQ(Q.Error.load(), 73);
  EXPECT_NE(R.launch(work, nullptr).find("(73)"), std::string::npos);
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, SubmitterMayReturnAfterCompletion) {
  Fake F;
  F.Hook = [](RootStep S) {
    if (S == RootStep::DoneStored)
      std::this_thread::yield();
  };
  TestRoot R(F.Group, "uid", F.ops());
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
  TestRoot R(F.Group, "uid", F.ops());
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
  TestRoot R(F.Group, "uid", std::move(Ops));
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
    TestRoot R(F.Group, "uid", std::move(Ops));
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

TEST(RootQueue, StopWaitsForCallerAtLease) {
  Fake F;
  Latch Leased, Resume, Closed, Stopped;
  F.Hook = [&](RootStep S) {
    if (S == RootStep::Leased) {
      Leased.open();
      EXPECT_TRUE(Resume.wait());
    }
    if (S == RootStep::StopClosed)
      Closed.open();
  };
  TestRoot R(F.Group, "uid", F.ops());
  std::thread T([&] { EXPECT_NE(R.launch(work, nullptr), ""); });
  EXPECT_TRUE(Leased.wait());
  std::thread Stop([&] {
    EXPECT_TRUE(R.stop());
    Stopped.open();
  });
  EXPECT_TRUE(Closed.wait());
  EXPECT_FALSE(Stopped.wait(100ms));
  Resume.open();
  T.join();
  Stop.join();
  EXPECT_TRUE(R.unloadImage(R.Image));
}

TEST(RootQueue, ImageLeaseAcrossRootStates) {
  for (auto Step :
       {RootStep::LookupStart, RootStep::Elected, RootStep::RootRunning}) {
    Fake F;
    Latch Paused, Resume, Closing, Unloaded;
    F.Hook = [&](RootStep S) {
      if (S == Step) {
        Paused.open();
        EXPECT_TRUE(Resume.wait());
      }
      if (S == RootStep::Unloading)
        Closing.open();
    };
    TestRoot R(F.Group, "uid", F.ops());
    std::thread T([&] { EXPECT_EQ(R.launch(work, nullptr), ""); });
    EXPECT_TRUE(Paused.wait());
    std::thread Unload([&] {
      EXPECT_TRUE(R.unloadImage(R.Image));
      Unloaded.open();
    });
    EXPECT_TRUE(Closing.wait());
    EXPECT_FALSE(Unloaded.wait(50ms));
    EXPECT_NE(R.launch(work, nullptr).find("being unloaded"),
              std::string::npos);
    Resume.open();
    T.join();
    Unload.join();
    uint64_t Other = R.registerImage();
    EXPECT_NE(Other, R.Image);
    EXPECT_NE(R.launch(work, nullptr), "");
    EXPECT_EQ(R.launch(work, nullptr, Other), "");
    EXPECT_TRUE(R.unloadImage(Other));
    EXPECT_TRUE(R.stop());
  }
}

TEST(RootQueue, UnloadDormantAndFailed) {
  Fake F;
  F.EnterResult = 1;
  TestRoot R(F.Group, "uid", F.ops());
  EXPECT_TRUE(R.unloadImage(R.registerImage()));
  EXPECT_EQ(R.state(), GroupRoot::State::Dormant);
  EXPECT_NE(R.launch(work, nullptr), "");
  EXPECT_EQ(R.state(), GroupRoot::State::Failed);
  EXPECT_TRUE(R.unloadImage(R.Image));
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, WorkerNeverWaitsForItsImage) {
  Fake F;
  TestRoot R(F.Group, "uid", F.ops());
  void *Args[] = {&R};
  EXPECT_EQ(R.launch(
                [](void **Args) {
                  auto *R = static_cast<TestRoot *>(Args[0]);
                  std::thread Worker([&] {
                    FakeDomain = 3;
                    EXPECT_FALSE(R->unloadImage(R->Image));
                  });
                  Worker.join();
                },
                Args),
            "");
  EXPECT_NE(R.launch(work, nullptr), "");
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, WaitPolicies) {
  for (int Us : {0, 200, -1}) {
    Fake F;
    F.WaitUs = Us;
    TestRoot R(F.Group, "uid", F.ops());
    for (int I = 0; I < 100; ++I)
      EXPECT_EQ(R.launch(work, nullptr), "") << Us;
    EXPECT_TRUE(R.stop());
  }
}

TEST(RootQueue, RootSpinsForTheWaitTime) {
  // The root waits for work as libomp's threads do: it spins for the wait
  // time before it sleeps, and does not spin when passive. Only outcomes that
  // hold under any scheduling are checked: with an infinite or a long wait the
  // root never sleeps, even when idle for a while; with no wait or a short one
  // it has slept by the end of a long idle period.
  for (int Us : {-1, 10000000, 0, 1000}) {
    Fake F;
    F.WaitUs = Us;
    std::atomic<int> Sleeps{0};
    F.Hook = [&](RootStep S) { Sleeps += S == RootStep::RootSleeping; };
    TestRoot R(F.Group, "uid", F.ops());
    for (int I = 0; I < 100; ++I)
      EXPECT_EQ(R.launch(work, nullptr), "") << Us;
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    int Idle = Sleeps;
    EXPECT_EQ(R.launch(work, nullptr), "") << Us;
    EXPECT_TRUE(R.stop());
    if (Us < 0 || Us >= 1000000)
      EXPECT_EQ(Idle, 0) << Us; // spun through the run and the idle period
    else
      EXPECT_GT(Idle, 0) << Us; // slept once its wait time passed
  }
}

TEST(RootQueue, Poll) {
  // Poll returns once the condition holds, under every wait policy, and does
  // not look again after that.
  for (int Us : {0, 200, -1}) {
    Fake F;
    F.WaitUs = Us;
    GroupRoot R(F.Group, "uid", F.ops());
    int Looks = 0;
    R.poll([&] { return ++Looks == 20; });
    EXPECT_EQ(Looks, 20) << Us;
    std::atomic<bool> Done{false};
    std::thread Other([&] {
      std::this_thread::sleep_for(5ms);
      Done = true;
    });
    R.poll([&] { return Done.load(); });
    EXPECT_TRUE(Done) << Us;
    Other.join();
    EXPECT_EQ(F.Creates, 0) << Us; // needs no root
  }
}

TEST(RootQueue, OnGroupThread) {
  Fake F;
  TestRoot R(F.Group, "uid", F.ops());
  static TestRoot *Root;
  static bool Inside;
  Root = &R;
  Inside = false;
  EXPECT_FALSE(R.onGroupThread());
  EXPECT_EQ(R.launch([](void **) { Inside = Root->onGroupThread(); }, nullptr),
            "");
  EXPECT_TRUE(Inside);
  EXPECT_TRUE(R.stop());
}

TEST(RootQueue, IfIdle) {
  Fake F;
  GroupRoot R(F.Group, "uid", F.ops());
  int Ran = 0;
  auto Count = [&] { ++Ran; };
  EXPECT_TRUE(R.ifIdle(Count)); // no root yet
  uint64_t Image = R.registerImage();
  static Latch *Inside, *Leave;
  Latch A, B;
  Inside = &A;
  Leave = &B;
  std::thread Caller([&] {
    EXPECT_EQ(R.launch(
                  [](void **) {
                    Inside->open();
                    Leave->wait();
                  },
                  nullptr, Image),
              "");
  });
  ASSERT_TRUE(A.wait());
  EXPECT_FALSE(R.ifIdle(Count)); // a region runs
  B.open();
  Caller.join();
  EXPECT_TRUE(R.ifIdle(Count));
  EXPECT_TRUE(R.stop());
  EXPECT_TRUE(R.ifIdle(Count));
  EXPECT_EQ(Ran, 3);
}

TEST(RootQueue, GroupThreadNeverJoins) {
  // Leaked on purpose: a root abandoned by a stop from a group thread keeps
  // its state, as at process exit. Its thread runs on after this test and
  // calls back into the fake table, so the fake is leaked with it.
  Fake &F = *new Fake;
  auto *R = new TestRoot(F.Group, "uid", F.ops());
  static TestRoot *Root;
  static int StopResult;
  Root = R;
  StopResult = -1;
  EXPECT_EQ(R->launch([](void **) { StopResult = Root->stop(); }, nullptr), "");
  EXPECT_EQ(StopResult, 0);
}

TEST(RootQueue, ForkChildRefusesBeforeAnyLock) {
  Fake F;
  TestRoot R(F.Group, "uid", F.ops());
  EXPECT_EQ(R.launch(work, nullptr), "");
  pid_t Pid = fork();
  ASSERT_GE(Pid, 0);
  if (Pid == 0) {
    GroupRoot::enterForkChild();
    if (R.stop() || R.registerImage() || R.unloadImage(R.Image))
      _exit(2);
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

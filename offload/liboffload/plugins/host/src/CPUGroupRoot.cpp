//===- CPUGroupRoot.cpp - The root thread of a CPU-group device -*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CPUGroupRoot.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sched.h>
#include <unistd.h>

using namespace llvm::offload::plugin::cpugroups;

namespace {
std::atomic<bool> ForkChild{false};
std::atomic<bool> ProcessExiting{false};

void markProcessExiting() {
  ProcessExiting.store(true, std::memory_order_relaxed);
}

void cpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield");
#elif defined(__riscv)
  // PAUSE is a FENCE hint, so this is valid on CPUs without Zihintpause.
  asm volatile(".insn i 0x0f, 0, x0, x0, 0x010");
#endif
}

// Spin until Ready() holds or Us microseconds pass (-1: no limit, 0: do not
// spin), yielding now and then. Returns Ready().
template <typename Pred> bool spinFor(int Us, Pred Ready) {
  if (Us == 0)
    return Ready();
  auto Start = std::chrono::steady_clock::now();
  for (unsigned Spins = 1; !Ready(); ++Spins) {
    if ((Spins & 1023) == 0) {
      if (Us > 0 && std::chrono::steady_clock::now() - Start >=
                        std::chrono::microseconds(Us))
        return Ready();
      sched_yield();
    }
    cpuRelax();
  }
  return true;
}

std::string errnoText(int Err) {
  char Buf[128];
  // GNU strerror_r may return a static string instead of filling Buf.
#if defined(__GLIBC__) && defined(_GNU_SOURCE)
  return strerror_r(Err, Buf, sizeof(Buf));
#else
  return strerror_r(Err, Buf, sizeof(Buf)) ? "error " + std::to_string(Err)
                                           : std::string(Buf);
#endif
}

std::string cpuList(const std::vector<int> &CPUs) {
  std::string S;
  for (int CPU : CPUs)
    S += (S.empty() ? "" : ",") + std::to_string(CPU);
  return S;
}
} // namespace

int GroupRoot::lookupDeviceNum(const RootOps &Ops, const std::string &Uid,
                               std::string &Msg) {
  if (!Ops.DeviceFromUid || !Ops.UidFromDevice || !Ops.NumDevices ||
      !Ops.InitialDevice) {
    Msg = "libomptarget's device lookup is not available";
    return -1;
  }
  int N = Ops.DeviceFromUid(Uid.c_str());
  if (N < 0 || N >= Ops.NumDevices() || N == Ops.InitialDevice()) {
    Msg =
        "no device number for UID " + Uid + " (got " + std::to_string(N) + ")";
    return -1;
  }
  const char *Back = Ops.UidFromDevice(N);
  if (!Back || Uid != Back) {
    Msg = "device " + std::to_string(N) + " has UID " +
          (Back ? Back : "(none)") + ", not " + Uid;
    return -1;
  }
  return N;
}

void GroupRoot::enterForkChild() {
  ForkChild.store(true, std::memory_order_relaxed);
}
bool GroupRoot::inForkChild() {
  return ForkChild.load(std::memory_order_relaxed);
}
bool GroupRoot::processExiting() {
  return ProcessExiting.load(std::memory_order_relaxed);
}

GroupRoot::GroupRoot(const CPUGroup &Group, std::string Uid, RootOps Ops)
    : Group(Group), Uid(std::move(Uid)), Ops(std::move(Ops)) {
  int Rc = pthread_mutex_init(&Lock, nullptr);
  if (!Rc)
    Rc = pthread_cond_init(&Work, nullptr);
  if (!Rc)
    Rc = pthread_cond_init(&StateChanged, nullptr);
  if (!Rc)
    Rc = pthread_cond_init(&JobDone, nullptr);
  if (Rc) {
    // Leak whatever was created: nothing below uses the objects then.
    SyncFailure =
        "CPU group '" + Group.Name +
        "': cannot create its synchronization objects: " + errnoText(Rc);
  }
}

GroupRoot::~GroupRoot() {
  if (inForkChild() || Abandoned || !SyncFailure.empty())
    return;
  pthread_cond_destroy(&JobDone);
  pthread_cond_destroy(&StateChanged);
  pthread_cond_destroy(&Work);
  pthread_mutex_destroy(&Lock);
}

GroupRoot::State GroupRoot::state() {
  pthread_mutex_lock(&Lock);
  State Result = S;
  pthread_mutex_unlock(&Lock);
  return Result;
}

int GroupRoot::deviceNum() {
  pthread_mutex_lock(&Lock);
  int Result = DeviceNumKnown ? DeviceNum : -1;
  pthread_mutex_unlock(&Lock);
  return Result;
}

void GroupRoot::fail(std::string Msg) {
  S = State::Failed;
  Failure = std::move(Msg);
  pthread_cond_broadcast(&StateChanged);
}

uint64_t GroupRoot::registerImage() {
  if (inForkChild() || !SyncFailure.empty())
    return 0;
  // Exit handlers run in reverse order of registration. Registered after the
  // image's own unregistration handler, this one runs before it, so unloading
  // at exit knows the process is ending.
  std::atexit(markProcessExiting);
  pthread_mutex_lock(&Lock);
  uint64_t Image = ++NextImage;
  Images.try_emplace(Image);
  pthread_mutex_unlock(&Lock);
  return Image;
}

bool GroupRoot::unloadImage(uint64_t Image) {
  if (inForkChild() || !SyncFailure.empty())
    return false;
  bool CanWait = Ops.ThreadDeviceNum() < 0;
  pthread_mutex_lock(&Lock);
  auto It = Images.find(Image);
  if (It == Images.end() || It->second.Unloading) {
    pthread_mutex_unlock(&Lock);
    return false;
  }
  // References remain valid across a rehash. Only this unloader can
  // erase the entry, and the wait drops Lock while the root runs.
  ImageState &State = It->second;
  State.Unloading = true;
  hook(RootStep::Unloading);
  if (!CanWait && State.Leases) {
    pthread_mutex_unlock(&Lock);
    return false;
  }
  while (State.Leases)
    pthread_cond_wait(&StateChanged, &Lock);
  Images.erase(Image);
  pthread_mutex_unlock(&Lock);
  return true;
}

void GroupRoot::leaveLocked(uint64_t Image) {
  Callers.fetch_sub(1, std::memory_order_seq_cst);
  bool Wake = Closing.load(std::memory_order_seq_cst);
  if (Image) {
    ImageState &State = Images.find(Image)->second;
    if (--State.Leases == 0 && State.Unloading)
      Wake = true;
  }
  if (Wake)
    pthread_cond_broadcast(&StateChanged);
}

// Starting ends only when both the starter and the root have recorded their
// part, so Ready never precedes a recorded handle. The first failure wins.
void GroupRoot::publishLocked() {
  if (!HandleRecorded || !RootReported || S != State::Starting)
    return;
  if (!StartFailure.empty()) {
    fail(StartFailure);
    // The root may already be asleep when the creator reports an error.
    wakeRootLocked();
  } else if (!RootFailure.empty())
    fail(RootFailure);
  else {
    S = State::Ready;
    pthread_cond_broadcast(&StateChanged);
  }
}

// Called with Lock held and S == Starting by the elected starter; returns
// with Lock held.
void GroupRoot::startLocked() {
  pthread_mutex_unlock(&Lock);
  hook(RootStep::Elected);
  std::string Err;
  if (int Rc = Ops.Prepare())
    Err = "CPU group '" + Group.Name + "': libomp refused to prepare (" +
          std::to_string(Rc) + ")";

  pthread_attr_t Attr;
  bool HaveAttr = false;
  if (Err.empty()) {
    if (int Rc = pthread_attr_init(&Attr))
      Err = "pthread_attr_init: " + errnoText(Rc);
    else
      HaveAttr = true;
  }
  if (Err.empty()) {
    // The root's stack follows OMP_STACKSIZE, at least PTHREAD_STACK_MIN,
    // rounded up to whole pages.
    long Page = sysconf(_SC_PAGESIZE);
    size_t Size = std::max<size_t>(Ops.StackSize(), PTHREAD_STACK_MIN);
    if (Page <= 0)
      Err = "cannot determine page size for the root stack";
    else if (Size > std::numeric_limits<size_t>::max() - (Page - 1))
      Err = "root stack size overflow";
    else {
      Size = (Size + Page - 1) / Page * Page;
      debug("starting the root of device " + std::to_string(DeviceNum) +
            ", stack " + std::to_string(Size) + " bytes, wait time " +
            std::to_string(Ops.WaitTimeUs ? Ops.WaitTimeUs() : 0) + " us");
      if (int Rc = pthread_attr_setstacksize(&Attr, Size))
        Err = "pthread_attr_setstacksize(" + std::to_string(Size) +
              "): " + errnoText(Rc);
    }
  }

  pthread_t T;
  bool Created = false;
  if (Err.empty()) {
    // The root starts with every signal blocked and restores this mask
    // itself before any region, so no worker inherits a blocked mask.
    sigset_t All;
    sigfillset(&All);
    if (int Rc = pthread_sigmask(SIG_SETMASK, &All, &CreatorMask))
      Err = "pthread_sigmask: " + errnoText(Rc);
    else {
      int CreateRc = Ops.CreateThread(&T, &Attr, rootMain, this);
      int RestoreRc = Ops.RestoreMask(&CreatorMask);
      if (CreateRc)
        Err = "CPU group '" + Group.Name +
              "': cannot create its root thread: " + errnoText(CreateRc);
      else {
        Created = true;
        if (RestoreRc)
          Err = "pthread_sigmask (creator): " + errnoText(RestoreRc);
      }
    }
  }
  if (HaveAttr)
    if (int Rc = Ops.DestroyAttr(&Attr); Rc && Err.empty())
      Err = "pthread_attr_destroy: " + errnoText(Rc);
  hook(RootStep::Created);
  hook(RootStep::StarterRecords);

  pthread_mutex_lock(&Lock);
  StartFailure = std::move(Err);
  if (Created) {
    Thread = T;
    Joinable = true;
  } else {
    RootReported = true; // no root will report
  }
  HandleRecorded = true;
  publishLocked();
}

void *GroupRoot::rootMain(void *Arg) {
  GroupRoot &R = *static_cast<GroupRoot *>(Arg);
  R.hook(RootStep::RootStarted);
  std::string Err;
  if (R.Ops.PrepareRootThread)
    Err = R.Ops.PrepareRootThread();
  if (Err.empty()) {
    // DeviceNum was stored under Lock before the starter was elected;
    // pthread_create orders it before this read.
    int Rc = R.Ops.Enter(R.DeviceNum, R.Group.CPUs.data(),
                         static_cast<int>(R.Group.CPUs.size()),
                         R.Group.Admitted.data());
    if (Rc)
      Err = "CPU group '" + R.Group.Name + "': libomp could not bind its " +
            "root to CPUs " + cpuList(R.Group.CPUs) + " (error " +
            std::to_string(Rc) + ")";
  }
  if (Err.empty() && R.Ops.CheckRootThread)
    Err = R.Ops.CheckRootThread();
#ifdef __linux__
  // Name the root itself. It may have already exited by the time the
  // starter records its handle.
  if (Err.empty()) {
    std::string Name = ("omp-" + R.Group.Name).substr(0, 15);
    if (int Rc = pthread_setname_np(pthread_self(), Name.c_str()))
      Err = "pthread_setname_np: " + errnoText(Rc);
  }
#endif
  if (int Rc = R.Ops.RestoreMask(&R.CreatorMask); Rc && Err.empty())
    Err = "pthread_sigmask (root): " + errnoText(Rc);
  R.hook(RootStep::RootRecords);

  R.debug(Err.empty() ? "root runs on CPUs " + cpuList(R.Group.CPUs) +
                            " as device " + std::to_string(R.DeviceNum)
                      : "root failed: " + Err);
  pthread_mutex_lock(&R.Lock);
  R.RootFailure = std::move(Err);
  R.RootReported = true;
  R.publishLocked();
  R.hook(RootStep::RootReported);
  bool Failed = R.S == State::Failed || !R.RootFailure.empty();
  while (!Failed) {
    // Wait for work as libomp's threads do: spin for the OpenMP wait time,
    // then sleep. Every change the loop waits for bumps WorkSeq under Lock.
    bool Spun = false;
    while (R.Queue.empty() && !R.StopRequested && R.S != State::Failed) {
      if (!Spun) {
        Spun = true;
        uint64_t Seen = R.WorkSeq.load(std::memory_order_relaxed);
        pthread_mutex_unlock(&R.Lock);
        int Us = R.Ops.WaitTimeUs ? R.Ops.WaitTimeUs() : 0;
        spinFor(Us, [&] {
          return R.WorkSeq.load(std::memory_order_acquire) != Seen;
        });
        pthread_mutex_lock(&R.Lock);
        continue;
      }
      R.hook(RootStep::RootSleeping);
      pthread_cond_wait(&R.Work, &R.Lock);
    }
    if (R.Queue.empty())
      break;
    Job *J = R.Queue.front();
    R.Queue.pop_front();
    pthread_mutex_unlock(&R.Lock);
    R.hook(RootStep::RootRunning);
    int Rc = R.Ops.Run(runJob, J);
    pthread_mutex_lock(&R.Lock);
    J->Result = Rc;
    // Done is the last access to the job: its submitter may destroy it as
    // soon as it sees Done.
    J->Done.store(true, std::memory_order_release);
    pthread_cond_broadcast(&R.JobDone);
    pthread_mutex_unlock(&R.Lock);
    R.hook(RootStep::DoneStored);
    pthread_mutex_lock(&R.Lock);
  }
  pthread_mutex_unlock(&R.Lock);
  return nullptr;
}

void GroupRoot::runJob(void *Arg) {
  Job *J = static_cast<Job *>(Arg);
  J->Func(J->Args);
}

void GroupRoot::wakeRootLocked() {
  WorkSeq.fetch_add(1, std::memory_order_release);
  pthread_cond_signal(&Work);
}

void GroupRoot::waitDone(Job &J) {
  // Spin for the OpenMP wait time (0: passive, -1: infinite), then sleep.
  int Us = Ops.WaitTimeUs ? Ops.WaitTimeUs() : 0;
  if (spinFor(Us, [&] { return J.Done.load(std::memory_order_acquire); }))
    return;
  pthread_mutex_lock(&Lock);
  while (!J.Done.load(std::memory_order_acquire))
    pthread_cond_wait(&JobDone, &Lock);
  pthread_mutex_unlock(&Lock);
}

std::string GroupRoot::launch(void (*Func)(void **), void **Args,
                              uint64_t Image) {
  // A fork child may have inherited Lock in any state; touch nothing.
  if (inForkChild())
    return "CPU-group devices are not available in a child process before "
           "exec";
  if (!SyncFailure.empty())
    return SyncFailure;
  // Either a stopper sees this caller, or this caller sees the stopper.
  Callers.fetch_add(1, std::memory_order_seq_cst);
  uint64_t Lease = 0;
  auto Refuse = [&](std::string Msg) {
    leaveLocked(Lease);
    pthread_mutex_unlock(&Lock);
    return Msg;
  };
  std::string Closed = "CPU group '" + Group.Name + "' is shutting down";
  if (Closing.load(std::memory_order_seq_cst)) {
    pthread_mutex_lock(&Lock);
    return Refuse(Closed);
  }
  pthread_mutex_lock(&Lock);
  auto It = Images.find(Image);
  if (It == Images.end() || It->second.Unloading)
    return Refuse("the kernel image is being unloaded");
  ++It->second.Leases;
  Lease = Image;
  pthread_mutex_unlock(&Lock);
  hook(RootStep::Leased);
  if (Ops.ThreadDeviceNum() >= 0) {
    pthread_mutex_lock(&Lock);
    return Refuse("target construct reached from inside a CPU-group device "
                  "region");
  }

  pthread_mutex_lock(&Lock);
  for (;;) {
    if (Closing.load(std::memory_order_seq_cst) || S == State::Stopping ||
        S == State::Stopped)
      return Refuse(Closed);
    if (S == State::Failed)
      return Refuse(Failure);
    if (S == State::Ready)
      break;
    if (S == State::Starting) {
      pthread_cond_wait(&StateChanged, &Lock);
      continue;
    }
    // Dormant. The device number comes first, before any state change and
    // holding no lock: the lookup takes libomptarget's device table lock.
    if (!DeviceNumKnown) {
      pthread_mutex_unlock(&Lock);
      hook(RootStep::LookupStart);
      std::string Msg;
      int N = lookupDeviceNum(Ops, Uid, Msg);
      pthread_mutex_lock(&Lock);
      if (!DeviceNumKnown && S == State::Dormant) {
        if (N < 0)
          fail("CPU group '" + Group.Name + "': " + Msg);
        else {
          DeviceNum = N;
          DeviceNumKnown = true;
        }
      }
      continue;
    }
    S = State::Starting;
    startLocked();
  }

  // Every refusal happened above; from here the job is accepted.
  if (inForkChild())
    return Refuse("CPU-group devices are not available in a child process "
                  "before exec");
  Job J;
  J.Func = Func;
  J.Args = Args;
  ++Submitters;
  Queue.push_back(&J);
  wakeRootLocked();
  pthread_mutex_unlock(&Lock);
  hook(RootStep::Submitted);

  waitDone(J);
  int Result = J.Result;

  hook(RootStep::CallerLeaving);
  pthread_mutex_lock(&Lock);
  --Submitters;
  std::string Msg;
  if (Result)
    Msg = "CPU group '" + Group.Name + "': libomp could not run the region (" +
          std::to_string(Result) + ")";
  leaveLocked(Lease);
  pthread_mutex_unlock(&Lock);
  return Msg;
}

bool GroupRoot::stop() {
  if (inForkChild())
    return false;
  if (!SyncFailure.empty())
    return true;
  Closing.store(true, std::memory_order_seq_cst);
  // A worker exiting inside a region cannot wait for itself.
  if (Ops.ThreadDeviceNum() >= 0) {
    Abandoned = true;
    pthread_mutex_lock(&Lock);
    StopRequested = true;
    wakeRootLocked();
    pthread_cond_broadcast(&StateChanged);
    pthread_mutex_unlock(&Lock);
    debug("left running: stopped from a thread of a CPU group");
    return false;
  }
  pthread_mutex_lock(&Lock);
  StopRequested = true;
  wakeRootLocked();
  pthread_cond_broadcast(&StateChanged);
  pthread_mutex_unlock(&Lock);
  hook(RootStep::StopClosed);

  pthread_mutex_lock(&Lock);
  // A stopper waits for Starting to end even if the root already returned;
  // then for what was accepted to finish and every caller to leave.
  while (S == State::Starting)
    pthread_cond_wait(&StateChanged, &Lock);
  // Only the elected stopper can finish the join. A second stop must
  // not grant permission to destroy the root while that join is pending.
  while (Joining)
    pthread_cond_wait(&StateChanged, &Lock);
  if (S == State::Stopped) {
    pthread_mutex_unlock(&Lock);
    return !Abandoned;
  }
  Joining = true;
  S = State::Stopping;
  while (!Queue.empty() || Submitters ||
         Callers.load(std::memory_order_seq_cst))
    pthread_cond_wait(&StateChanged, &Lock);
  bool Join = Joinable;
  Joinable = false;
  pthread_mutex_unlock(&Lock);
  if (Join) {
    hook(RootStep::StopJoining);
    if (pthread_join(Thread, nullptr))
      Abandoned = true;
  }
  debug(Abandoned ? "root could not be joined"
        : Join    ? "root stopped and joined"
                  : "stopped without a root");
  pthread_mutex_lock(&Lock);
  Joining = false;
  S = State::Stopped;
  pthread_cond_broadcast(&StateChanged);
  bool Joined = !Abandoned;
  pthread_mutex_unlock(&Lock);
  return Joined;
}

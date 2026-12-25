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
#include <tuple>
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
template <typename Pred> bool spinFor(int Us, bool SharedCPU, Pred Ready) {
  if (Us == 0)
    return Ready();
  // Spinning delays the peer when both threads share one logical CPU. Give it
  // the CPU before the first look and after every other one in that case.
  if (SharedCPU && !Ready())
    sched_yield();
  const unsigned YieldInterval = SharedCPU ? 1 : 128;
  auto Start = std::chrono::steady_clock::now();
  for (unsigned Spins = 1; !Ready(); ++Spins) {
    if (Spins % YieldInterval == 0) {
      if (Us > 0 && std::chrono::steady_clock::now() - Start >=
                        std::chrono::microseconds(Us))
        return Ready();
      sched_yield();
    }
    // Each look takes the line away from the thread that has to write it. On
    // cores with a slow interconnect, constant polling delays that write.
    for (int I = 0; I < 8; ++I)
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
  // One marker per plugin lifetime, even across repeated image loads.
  static const int Registration = std::atexit(markProcessExiting);
  if (Registration)
    return 0;
  pthread_mutex_lock(&Lock);
  uint64_t Image = ++NextImage;
  Images.try_emplace(Image);
  pthread_mutex_unlock(&Lock);
  return Image;
}

bool GroupRoot::finishesAtExit(uint64_t Sequence) const {
  for (int I = 0; I < 200 && processExiting() && !complete(Sequence); ++I) {
    timespec Delay = {0, 1000000};
    nanosleep(&Delay, nullptr);
  }
  return !processExiting() || complete(Sequence);
}

bool GroupRoot::unloadImage(uint64_t Image) {
  if (inForkChild() || !SyncFailure.empty())
    return false;
  bool CanWait = !onGroupThread();
  pthread_mutex_lock(&Lock);
  auto It = Images.find(Image);
  if (It == Images.end() || It->second.Unloading) {
    pthread_mutex_unlock(&Lock);
    return false;
  }
  // References remain valid across a rehash. Only this unloader can
  // erase the entry, and the waits drop Lock while the root runs.
  ImageState &State = It->second;
  State.Unloading = true;
  hook(RootStep::Unloading);
  if (!CanWait && (State.Starting || !complete(State.LastUse))) {
    // The host DSO may be gone. Permanently close admission for its kernels,
    // but keep the image mapped until the running job is finished.
    pthread_mutex_unlock(&Lock);
    return false;
  }
  while (State.Starting)
    pthread_cond_wait(&StateChanged, &Lock);
  uint64_t LastUse = State.LastUse;
  pthread_mutex_unlock(&Lock);
  if (!finishesAtExit(LastUse))
    return false;
  wait(LastUse);
  pthread_mutex_lock(&Lock);
  Images.erase(Image);
  pthread_mutex_unlock(&Lock);
  return true;
}

// Starting ends only when both the starter and the root have recorded their
// part, so Ready never precedes a recorded handle. The first failure wins.
void GroupRoot::publishLocked() {
  if (!HandleRecorded || !RootReported || S != State::Starting)
    return;
  if (!StartFailure.empty()) {
    fail(StartFailure);
    // The root may already be asleep when the creator reports an error.
    alertLocked();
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
      R.debug("pthread_setname_np: " + errnoText(Rc));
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
  bool Failed = !R.RootFailure.empty();
  pthread_mutex_unlock(&R.Lock);
  if (!Failed)
    R.serve();
  return nullptr;
}

void GroupRoot::serve() {
  for (uint64_t Head = 0;;) {
    if (!complete(Posted.load(std::memory_order_acquire))) {
      Slot &Next = Ring[Head++ % RingSize];
      execute(Next.Work);
      publish(Next.Sequence);
      continue;
    }
    if (!Alert.load(std::memory_order_acquire)) {
      idle();
      continue;
    }
    pthread_mutex_lock(&Lock);
    // Everything in the ring is older than what is in Overflow.
    if (!complete(Posted.load(std::memory_order_relaxed))) {
      pthread_mutex_unlock(&Lock);
      continue;
    }
    uint64_t Sequence = 0;
    Job J;
    if (!Overflow.empty()) {
      std::tie(Sequence, J) = std::move(Overflow.front());
      Overflow.pop_front();
    }
    bool Quit = StopRequested || S == State::Failed;
    if (Overflow.empty() && !Quit)
      Alert.store(false, std::memory_order_relaxed);
    pthread_mutex_unlock(&Lock);
    if (Sequence) {
      execute(J);
      publish(Sequence);
    } else if (Quit) {
      return;
    }
  }
}

void GroupRoot::execute(Job &J) {
  hook(RootStep::RootRunning);
  if (!J.IsKernel)
    J.Execute();
  else if (int Rc = Ops.Run(runJob, &J))
    J.Q->Error.store(Rc, std::memory_order_relaxed);
}

// Make the results of every job up to Sequence visible. The order with Waiters
// pairs with wait(): either the waiter sees this, or it is seen here.
void GroupRoot::publish(uint64_t Sequence) {
  Completed.store(Sequence, std::memory_order_seq_cst);
  if (Waiters.load(std::memory_order_seq_cst)) {
    pthread_mutex_lock(&Lock);
    pthread_cond_broadcast(&JobDone);
    pthread_mutex_unlock(&Lock);
  }
  hook(RootStep::DoneStored);
}

bool GroupRoot::hasWork() const {
  return !complete(Posted.load(std::memory_order_seq_cst)) ||
         Alert.load(std::memory_order_seq_cst);
}

// Wait for work as libomp's threads do: spin for the OpenMP wait time, then
// sleep.
void GroupRoot::idle() {
  int CPU = sched_getcpu();
  if (RootCPU.load(std::memory_order_relaxed) != CPU)
    RootCPU.store(CPU, std::memory_order_relaxed);
  int Us = Ops.WaitTimeUs ? Ops.WaitTimeUs() : 0;
  if (spinFor(Us, SharedCPU.load(std::memory_order_relaxed),
              [&] { return hasWork(); }))
    return;
  // Pairs with enqueue() and alertLocked(): either they see Asleep, or the new
  // work is seen here.
  Asleep.store(true, std::memory_order_seq_cst);
  pthread_mutex_lock(&Lock);
  while (!hasWork()) {
    hook(RootStep::RootSleeping);
    pthread_cond_wait(&Work, &Lock);
  }
  pthread_mutex_unlock(&Lock);
  Asleep.store(false, std::memory_order_relaxed);
}

void GroupRoot::runJob(void *Arg) {
  Job *J = static_cast<Job *>(Arg);
  J->Execute();
}

void GroupRoot::alertLocked() {
  Alert.store(true, std::memory_order_seq_cst);
  pthread_cond_signal(&Work);
}

std::string GroupRoot::launch(void (*Func)(void **), void **Args,
                              uint64_t Image) {
  if (!Image)
    return "invalid kernel image";
  CallerRef Ref(Callers);
  Stream Q;
  std::string Msg = enqueue(Q, [=] { Func(Args); }, Image);
  if (!Msg.empty())
    return Msg;
  uint64_t Sequence = Q.Last.load(std::memory_order_relaxed);
  // Only a launcher with no earlier work can expect a short hand-off. Leave
  // the other CPUs available to the job currently running.
  wait(Sequence, Completed.load(std::memory_order_relaxed) + 1 >= Sequence);
  hook(RootStep::CallerLeaving);
  if (int Rc = Q.Error.load(std::memory_order_relaxed))
    return "CPU group '" + Group.Name + "': libomp could not run the region (" +
           std::to_string(Rc) + ")";
  return {};
}

void GroupRoot::wait(uint64_t Sequence, bool Spin) {
  if (complete(Sequence))
    return;
  int Us = Spin && Ops.WaitTimeUs ? Ops.WaitTimeUs() : 0;
  if (spinFor(Us, SharedCPU.load(std::memory_order_relaxed),
              [&] { return complete(Sequence); }))
    return;
  Waiters.fetch_add(1, std::memory_order_seq_cst);
  pthread_mutex_lock(&Lock);
  while (Completed.load(std::memory_order_seq_cst) < Sequence)
    pthread_cond_wait(&JobDone, &Lock);
  pthread_mutex_unlock(&Lock);
  Waiters.fetch_sub(1, std::memory_order_relaxed);
}

void GroupRoot::poll(function_ref<bool()> Done) {
  if (spinFor(Ops.WaitTimeUs ? Ops.WaitTimeUs() : 0, /*SharedCPU=*/false, Done))
    return;
  do {
    timespec Delay = {0, 50000};
    nanosleep(&Delay, nullptr);
  } while (!Done());
}

std::string GroupRoot::enqueue(Stream &Q, unique_function<void()> Execute,
                               uint64_t Image) {
  // A fork child may have inherited Lock in any state; touch nothing.
  if (inForkChild())
    return "CPU-group devices are not available in a child process before "
           "exec";
  if (!SyncFailure.empty())
    return SyncFailure;
  CallerRef Ref(Callers);
  bool FromGroup = onGroupThread();
  pthread_mutex_lock(&Lock);
  ImageState *Pinned = nullptr;
  auto Unpin = [&] {
    if (Pinned && --Pinned->Starting == 0 && Pinned->Unloading)
      pthread_cond_broadcast(&StateChanged);
    Pinned = nullptr;
  };
  auto Refuse = [&](std::string Msg) {
    Unpin();
    pthread_mutex_unlock(&Lock);
    return Msg;
  };
  auto Closed = [&] {
    return Refuse("CPU group '" + Group.Name + "' is shutting down");
  };
  if (Closing.load(std::memory_order_relaxed))
    return Closed();
  if (Image) {
    auto It = Images.find(Image);
    if (It == Images.end() || It->second.Unloading)
      return Refuse("the kernel image is being unloaded");
    Pinned = &It->second;
    ++Pinned->Starting;
  }
  // Test hooks may wait for a competing submitter or stopper.
  if (Ops.Hook) {
    pthread_mutex_unlock(&Lock);
    hook(RootStep::Leased);
    pthread_mutex_lock(&Lock);
  }
  if (FromGroup)
    return Refuse("target construct reached from inside a CPU-group device "
                  "region");

  for (;;) {
    if (Closing.load(std::memory_order_relaxed))
      return Closed();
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
  uint64_t Sequence = ++Issued;
  if (Pinned)
    Pinned->LastUse = Sequence;
  Unpin();
  Q.Last.store(Sequence, std::memory_order_release);
  int CPU = sched_getcpu();
  bool Shared = CPU >= 0 && RootCPU.load(std::memory_order_relaxed) == CPU;
  if (SharedCPU.load(std::memory_order_relaxed) != Shared)
    SharedCPU.store(Shared, std::memory_order_relaxed);

  Job J{std::move(Execute), &Q, Image != 0};
  Slot &Next = Ring[Tail % RingSize];
  if (Overflow.empty() && complete(Next.Sequence)) {
    // This also destroys the closure that used the slot before.
    Next.Work = std::move(J);
    Next.Sequence = Sequence;
    ++Tail;
    // Q may be gone as soon as the root sees this.
    Posted.store(Sequence, std::memory_order_seq_cst);
    if (Asleep.load(std::memory_order_seq_cst))
      pthread_cond_signal(&Work);
  } else {
    Overflow.emplace_back(Sequence, std::move(J));
    alertLocked();
  }
  pthread_mutex_unlock(&Lock);
  hook(RootStep::Submitted);
  return {};
}

bool GroupRoot::ifIdle(const std::function<void()> &Fn) {
  if (inForkChild() || !SyncFailure.empty())
    return false;
  pthread_mutex_lock(&Lock);
  bool Idle = complete(Issued) && S != State::Starting;
  if (Idle)
    Fn();
  pthread_mutex_unlock(&Lock);
  return Idle;
}

bool GroupRoot::stop() {
  if (inForkChild())
    return false;
  if (!SyncFailure.empty())
    return true;
  // A worker exiting inside a region cannot wait for itself.
  bool FromGroup = onGroupThread();
  if (FromGroup)
    Abandoned = true;
  pthread_mutex_lock(&Lock);
  Closing.store(true, std::memory_order_relaxed);
  StopRequested = true;
  alertLocked();
  pthread_cond_broadcast(&StateChanged);
  pthread_mutex_unlock(&Lock);
  if (FromGroup) {
    debug("left running: stopped from a thread of a CPU group");
    return false;
  }
  hook(RootStep::StopClosed);

  pthread_mutex_lock(&Lock);
  // A stopper waits for Starting to end even if the root already returned.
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
  bool Join = Joinable;
  Joinable = false;
  uint64_t Last = Issued;
  pthread_mutex_unlock(&Lock);
  // The root finishes every job it accepted before it returns.
  if (Join) {
    hook(RootStep::StopJoining);
    if (!finishesAtExit(Last) || pthread_join(Thread, nullptr))
      Abandoned = true;
  }
  // Callers leave without taking Lock and cannot signal it, but none of them
  // can wait for anything anymore.
  while (!Abandoned && Callers.load(std::memory_order_acquire)) {
    timespec Delay = {0, 100000};
    nanosleep(&Delay, nullptr);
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

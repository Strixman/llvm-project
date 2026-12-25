//===----------- rtl.cpp - Target independent OpenMP target RTL -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Initialization and tear down of the offload runtime.
//
//===----------------------------------------------------------------------===//

#include "OpenMP/OffloadRTL.h"
#include "OffloadPolicy.h"
#include "OpenMP/OMPT/Callback.h"
#include "PluginManager.h"

#include "Profile.h"
#include "Shared/CPUDomain.h"
#include "Shared/Debug.h"

#include "llvm/Support/SaveAndRestore.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iterator>
#include <mutex>
#include <thread>
#ifdef __linux__
#include <dlfcn.h>
#include <pthread.h>
#include <sys/auxv.h>
#endif

#if defined(__linux__) && defined(__ELF__)
// Missing in an older libomp.
extern "C" void __kmpc_finish_target_tasks()
    __attribute__((weak, visibility("default")));
#endif

using namespace llvm::omp::target::debug;
using llvm::omp::target::OmpPluginManager;

static std::mutex &getPluginMutex() {
  static std::mutex Mutex;
  return Mutex;
}
/// Guards PM and TornDown against the shutdown callback.
static std::mutex &getTeardownMutex() {
  static std::mutex Mutex;
  return Mutex;
}
static uint32_t RefCount = 0;
static bool TornDown = false;
// A shutdown callback is pending in liboffload; register at most one.
static bool ShutdownCallbackPending = false;
static bool teardownRuntime();
static void shutdownCallback(void *);
static std::atomic<bool> RTLAlive{false};

namespace {
/// Operations and completion queries in progress. Every launch counts itself,
/// so threads are spread over several counters, each on its own cache line.
struct alignas(64) UseCounter {
  std::atomic<unsigned> Operations{0};
  std::atomic<unsigned> Polls{0};
};
} // namespace
static UseCounter UseCounters[32];
static std::atomic<unsigned> NextUseCounter{0};
static thread_local UseCounter *LocalCounter;
static thread_local unsigned LocalUses;
static thread_local unsigned LocalPolls;

static unsigned countUses(std::atomic<unsigned> UseCounter::*Kind) {
  unsigned Sum = 0;
  for (UseCounter &C : UseCounters)
    Sum += C.*Kind;
  return Sum;
}
// The devices have finished everything that was submitted to them.
static std::atomic<bool> WorkFinished{false};
static std::atomic<bool> ShuttingDown{false};
// A region running on a group root can query its device count while the
// launcher is draining on a different thread. Do not retain PM to answer it.
static std::atomic<int> DrainingDeviceCount{0};
// Set before the runtime shuts down because the process ends, not because the
// last image is unloaded.
static std::atomic<bool> ProcessExiting{false};
static thread_local bool OwnsManager;

bool targetWorkFinished() { return WorkFinished; }
bool targetShuttingDown() { return ShuttingDown; }
int drainingDeviceCount() { return DrainingDeviceCount; }

TargetRuntimeUse::TargetRuntimeUse(Kind K) : K(K) {
  // Exit handlers run in reverse order, so this one precedes the unregistration
  // of the images, which are registered before the first operation.
  [[maybe_unused]] static const int Marker =
      std::atexit([] { ProcessExiting = true; });
  // What this thread already does holds the runtime.
  Active = LocalUses || (K == Kind::Routine && OwnsManager && PM);
  if (Active || !RTLAlive)
    return;
  if (!LocalCounter)
    LocalCounter = &UseCounters[NextUseCounter++ % std::size(UseCounters)];
  std::atomic<unsigned> &Count =
      K == Kind::Poll ? LocalCounter->Polls : LocalCounter->Operations;
  ++Count;
  // Pair the recheck with teardown closing admission before it counts.
  if (!RTLAlive) {
    --Count;
    return;
  }
  Counted = true;
  ++(K == Kind::Poll ? LocalPolls : LocalUses);
  Active = true;
}

TargetRuntimeUse::~TargetRuntimeUse() {
  if (!Counted)
    return;
  --(K == Kind::Poll ? LocalPolls : LocalUses);
  --(K == Kind::Poll ? LocalCounter->Polls : LocalCounter->Operations);
}

OmpPluginManager *PM = nullptr;

/// Check deleted and deprecated features, such as environment variables.
static void checkRuntimeEnvironment() {
  const char *ShmemEnvarName = "LIBOMPTARGET_SHARED_MEMORY_SIZE";
  if (std::getenv(ShmemEnvarName))
    MESSAGE("Warning: %s is no longer valid. Please use OpenMP clause "
            "'dyn_groupprivate' instead.\n",
            ShmemEnvarName);
}

/// Refuse new target operations and wait for the running ones. Returns false if
/// the calling thread ends the process from inside an operation, as a tool
/// callback or a thread of a CPU group. That operation never finishes and
/// keeps using the runtime, so nothing may be torn down. Neither may it if the
/// process ends while another thread stays in an operation: that can last
/// forever, or need a worker that called exit().
static bool closeAdmission() {
  // Snapshot before closing admission. A reentrant exit may already own the
  // devices lock and cannot drain its own operation.
  if (!ShuttingDown && !LocalUses && !LocalPolls)
    DrainingDeviceCount = PM->getNumDevices();
  ShuttingDown = true;
  RTLAlive = false;
  auto Wait = [] {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  };
  // A poll never blocks, so it can always be waited for. liboffload can still
  // release its devices in its own exit handler.
  while (countUses(&UseCounter::Polls) > LocalPolls)
    Wait();
  if (LocalUses || LocalPolls || llvm::offload::getCPUDomainDeviceNum() >= 0)
    return false;
  for (int I = 0; countUses(&UseCounter::Operations); ++I) {
    if (ProcessExiting && I == 2000)
      return false;
    Wait();
  }
  return true;
}

/// Idempotent teardown, called from deinitRuntime() and the shutdown callback.
/// Must not call olShutDown or take the plugin mutex.
static bool teardownRuntimeLocked() {
  if (!PM || TornDown)
    return true;

  ODBG(ODT_Deinit) << "Tearing down offload library!";
  if (!closeAdmission())
    return false;
  TornDown = true;
  llvm::SaveAndRestore<bool> Owner(OwnsManager, true);
  // Must precede device deinit: the backends may be unloaded afterwards.
  PM->InteropTbl.clear();
  PM->deinitDevices();
  return true;
}

static bool teardownRuntime() {
  std::scoped_lock<std::mutex> Lock(getTeardownMutex());
  return teardownRuntimeLocked();
}

/// True if an image is part of the program itself. It is then unregistered only
/// when the process ends, after the program's own exit handlers.
static bool isInProgram([[maybe_unused]] const void *Image) {
#ifdef __linux__
  Dl_info Program, Info;
  return dladdr(reinterpret_cast<void *>(getauxval(AT_ENTRY)), &Program) &&
         dladdr(Image, &Info) && Program.dli_fbase == Info.dli_fbase;
#else
  return false;
#endif
}

/// Wait for the target tasks of the thread that ends the process. libomp does
/// so as well, but only after this runtime is gone.
static void finishTargetTasks() {
#if defined(__linux__) && defined(__ELF__)
  if (!LocalUses && __kmpc_finish_target_tasks)
    __kmpc_finish_target_tasks();
#endif
}

bool targetProcessExiting() { return ProcessExiting && !OwnsManager; }

static void shutdownCallback(void *) {
  // Otherwise the runtime already shut down and now releases liboffload.
  if (RTLAlive)
    ProcessExiting = true;
  std::scoped_lock<std::mutex> Lock(getTeardownMutex());
  // liboffload drops the callback once it ran.
  ShutdownCallbackPending = false;
  teardownRuntimeLocked();
}

void initRuntime() {
  std::scoped_lock<std::mutex> Lock(getPluginMutex());
  Profiler::get();
  TIMESCOPE();

  checkRuntimeEnvironment();

  RefCount++;
  if (RefCount == 1) {
    assert(!PM && "Runtime already initialized");
    {
      std::scoped_lock<std::mutex> TeardownLock(getTeardownMutex());
      PM = new llvm::omp::target::OmpPluginManager();
      TornDown = false;
    }

    llvm::SaveAndRestore<bool> Owner(OwnsManager, true);
    ODBG(ODT_Init) << "Init offload library!";
#ifdef OMPT_SUPPORT
    // Initialize OMPT first
    llvm::omp::target::ompt::connectLibrary();
#endif

    if (!OffloadPolicy::isOffloadDisabled())
      PM->init();
    else
      ODBG(ODT_Init) << "Offload is disabled. Skipping plugin initialization";
    PM->registerDelayedLibraries();
    // Tear down before liboffload deinitializes the platforms at exit.
    if (PM->isLibOffloadInitialized()) {
      std::scoped_lock<std::mutex> TeardownLock(getTeardownMutex());
      if (!ShutdownCallbackPending) {
        if (ol_result_t Res =
                olRegisterShutdownCallback(shutdownCallback, nullptr))
          REPORT() << "Failed to register shutdown callback: " << Res->Details;
        else
          ShutdownCallbackPending = true;
      }
    }

#ifdef __linux__
    // Only the calling thread survives fork. Never drain operations owned by
    // vanished launchers during inherited exit callbacks.
    static_assert(std::atomic<unsigned>::is_always_lock_free);
    static const int AtFork = pthread_atfork(nullptr, nullptr, [] {
      for (UseCounter &C : UseCounters) {
        C.Operations.store(&C == LocalCounter ? LocalUses : 0);
        C.Polls.store(&C == LocalCounter ? LocalPolls : 0);
      }
    });
    if (AtFork)
      REPORT() << "Failed to register target runtime fork handler: " << AtFork;
#endif
    // RTL initialization is complete
    WorkFinished = false;
    ShuttingDown = false;
    RTLAlive = true;
  }
}

void unregisterLibrary(__tgt_bin_desc *Desc) {
  bool Last;
  {
    std::lock_guard<std::mutex> Guard(getPluginMutex());
    Last = RefCount == 1;
  }
  if (Last) {
    if (isInProgram(Desc))
      ProcessExiting = true;
    if (ProcessExiting)
      finishTargetTasks();
    if (!closeAdmission())
      return;
  }
  // Image destructors may call into the loader. Do not hold the plugin
  // mutex across them.
  llvm::SaveAndRestore<bool> Owner(OwnsManager, Last);
  PM->unregisterLib(Desc);
  deinitRuntime();
}

void deinitRuntime() {
  std::scoped_lock<std::mutex> Lock(getPluginMutex());
  assert(PM && "Runtime not initialized");

  if (RefCount == 1) {
    ODBG(ODT_Deinit) << "Deinit offload library!";
    if (!teardownRuntime())
      return;
    llvm::SaveAndRestore<bool> Owner(OwnsManager, true);
    PM->deinit();
    // Only releasing the platforms above is sure to finish the work of a
    // device, such as a region still running on the root of a CPU group.
    WorkFinished = true;
    DrainingDeviceCount = 0;
    std::scoped_lock<std::mutex> TeardownLock(getTeardownMutex());
    delete PM;
    PM = nullptr;
#ifdef OMPT_SUPPORT
    llvm::omp::target::ompt::disconnectLibrary();
#endif
  }

  RefCount--;
}

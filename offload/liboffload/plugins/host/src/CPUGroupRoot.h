//===- CPUGroupRoot.h - The root thread of a CPU-group device ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Each CPU-group device has one persistent root thread. libomp confines the
// root and every worker it creates to the group's CPUs (a CPU domain); a
// launch hands the region to the root and waits for it. The state machine is
// built on pthread objects so that a fork child never runs a destructor of a
// joinable std::thread.
//
//===----------------------------------------------------------------------===//

#ifndef OFFLOAD_PLUGINS_HOST_CPUGROUPROOT_H
#define OFFLOAD_PLUGINS_HOST_CPUGROUPROOT_H

#include "CPUGroups.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <pthread.h>
#include <signal.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace llvm::offload::plugin::cpugroups {

/// Points of the protocol where RootQueueTest can stop a thread.
enum class RootStep {
  Leased,         ///< The caller is counted and the image is pinned.
  Unloading,      ///< New launches of this image are now refused.
  LookupStart,    ///< A caller is about to look up the device number.
  Elected,        ///< The starter was elected, before prepare.
  Created,        ///< The starter's pthread_create returned.
  StarterRecords, ///< The starter is about to record the handle.
  RootStarted,    ///< The root thread's first instruction.
  RootRecords,    ///< The root is about to record its start result.
  RootReported,   ///< The root has published its start result under Lock.
  RootSleeping,   ///< The root found no work in its wait time and sleeps.
  Submitted,      ///< A job was accepted.
  RootRunning,    ///< The root popped a job and is about to run it.
  DoneStored,     ///< The root published Done.
  CallerLeaving,  ///< A caller is about to give back Callers.
  StopClosed,     ///< A stopper closed admission.
  StopJoining,    ///< A stopper is about to join the root.
};

/// Everything a root needs from outside. The plugin fills it from libomp's
/// CPU-domain table and libomptarget; RootQueueTest uses fakes.
struct RootOps {
  std::function<int()> Prepare;
  std::function<int(int DeviceNum, const int *CPUs, int N,
                    const unsigned char *Admitted)>
      Enter;
  std::function<int(void (*Fn)(void *), void *Arg)> Run;
  std::function<int()> ThreadDeviceNum;
  std::function<int()> WaitTimeUs;
  std::function<size_t()> StackSize;
  /// libomptarget's identity entry points (omp_get_device_from_uid,
  /// omp_get_uid_from_device, omp_get_num_devices, omp_get_initial_device).
  /// The root checks their answers; any of them may be missing.
  std::function<int(const char *Uid)> DeviceFromUid;
  std::function<const char *(int DeviceNum)> UidFromDevice;
  std::function<int()> NumDevices;
  std::function<int()> InitialDevice;
  /// Runs first on the root, with every signal blocked. A non-empty result
  /// fails the device with that message.
  std::function<std::string()> PrepareRootThread;
  /// Runs on the root right after it entered its CPUs (for example a vector
  /// length check). A non-empty result fails the device.
  std::function<std::string()> CheckRootThread;
  std::function<int(pthread_t *, const pthread_attr_t *, void *(*)(void *),
                    void *)>
      CreateThread = [](pthread_t *T, const pthread_attr_t *A,
                        void *(*F)(void *),
                        void *Arg) { return pthread_create(T, A, F, Arg); };
  std::function<int(const sigset_t *)> RestoreMask = [](const sigset_t *Mask) {
    return pthread_sigmask(SIG_SETMASK, Mask, nullptr);
  };
  std::function<int(pthread_attr_t *)> DestroyAttr = pthread_attr_destroy;
  /// Test hook; empty in the plugin.
  std::function<void(RootStep)> Hook;
  /// Debug output (LIBOMPTARGET_DEBUG in the plugin); may be empty.
  std::function<void(const std::string &)> Debug;
};

class GroupRoot {
public:
  enum class State { Dormant, Starting, Ready, Failed, Stopping, Stopped };

  GroupRoot(const CPUGroup &Group, std::string Uid, RootOps Ops);
  /// Destroys the synchronization objects unless the root could not be
  /// joined (a stop from a group thread), in which case they are leaked on
  /// purpose: the process is exiting under them.
  ~GroupRoot();
  GroupRoot(const GroupRoot &) = delete;
  GroupRoot &operator=(const GroupRoot &) = delete;

  /// Kernels cache a serial number, never a pointer into an image that
  /// unload may have already freed. Serials are local to this device.
  uint64_t registerImage();
  bool unloadImage(uint64_t Image);

  /// Run Func(Args) as one region on the group's root and wait for it.
  /// Returns an empty string on success, else why it failed.
  std::string launch(void (*Func)(void **), void **Args, uint64_t Image);

  /// Close admission, finish what was accepted, and join the root. From a
  /// thread of any group it neither waits nor joins, and returns false.
  bool stop();

  /// For the fork child handler: from now on every launch is refused before
  /// any lock is touched.
  static void enterForkChild();
  static bool inForkChild();
  /// True once exit handlers have started to run, for any image registered
  /// with a root.
  static bool processExiting();

  /// The device number for Uid, checked: in range, not the initial device
  /// (libomp's forwarding copy of the lookup can answer that), and mapping
  /// back to Uid. -1 with a message otherwise.
  static int lookupDeviceNum(const RootOps &Ops, const std::string &Uid,
                             std::string &Msg);

  State state();
  int deviceNum();

private:
  struct Job {
    void (*Func)(void **);
    void **Args;
    int Result = -1;               // written by the root under Lock
    std::atomic<bool> Done{false}; // the root's last access to the job
  };

  void hook(RootStep Step) {
    if (Ops.Hook)
      Ops.Hook(Step);
  }
  void debug(const std::string &Msg) {
    if (Ops.Debug)
      Ops.Debug("CPU group '" + Group.Name + "': " + Msg);
  }
  static void *rootMain(void *Arg);
  static void runJob(void *Arg);
  void startLocked(); // called with Lock held, returns with Lock held
  void publishLocked();
  void fail(std::string Msg);
  void leaveLocked(uint64_t Image);
  void wakeRootLocked();
  void waitDone(Job &J);

  const CPUGroup &Group;
  const std::string Uid;
  RootOps Ops;
  int DeviceNum = -1;
  bool DeviceNumKnown = false;
  std::atomic<int> Callers{0};
  std::atomic<bool> Closing{false};
  pthread_mutex_t Lock;
  pthread_cond_t Work;
  std::atomic<uint64_t> WorkSeq{0}; // bumped under Lock with every Work signal
  pthread_cond_t StateChanged;
  pthread_cond_t JobDone;
  State S = State::Dormant;
  bool HandleRecorded = false, RootReported = false;
  std::string RootFailure, StartFailure;
  std::string Failure;     // final once S == Failed
  std::string SyncFailure; // the synchronization objects could not be made
  bool StopRequested = false, Joinable = false, Joining = false;
  std::atomic<bool> Abandoned{false};
  pthread_t Thread;
  sigset_t CreatorMask;
  struct ImageState {
    unsigned Leases = 0;
    bool Unloading = false;
  };
  uint64_t NextImage = 0;
  std::unordered_map<uint64_t, ImageState> Images;
  std::deque<Job *> Queue;
  int Submitters = 0;
};

} // namespace llvm::offload::plugin::cpugroups

#endif // OFFLOAD_PLUGINS_HOST_CPUGROUPROOT_H

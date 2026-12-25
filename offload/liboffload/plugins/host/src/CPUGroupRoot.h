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
// device queue hands operations to the root in submission order. The state
// machine is built on pthread objects so that a fork child never runs a
// destructor of a joinable std::thread.
//
//===----------------------------------------------------------------------===//

#ifndef OFFLOAD_PLUGINS_HOST_CPUGROUPROOT_H
#define OFFLOAD_PLUGINS_HOST_CPUGROUPROOT_H

#include "CPUGroups.h"

#include "llvm/ADT/FunctionExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <array>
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
  Submitted,      ///< A synchronous launch was accepted.
  RootRunning,    ///< The root popped a job and is about to run it.
  DoneStored,     ///< The root published the completed sequence.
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

  // Each liboffload queue points to the last operation it issued on this
  // device. All queues on a device feed the same FIFO, so one completion
  // counter also implements event snapshots without keeping jobs alive.
  struct Stream {
    std::atomic<uint64_t> Last{0};
    std::atomic<int> Error{0};
    /// Ticket of a copy engine's copy that follows Last, or 0. Guarded by the
    /// mutex of the queue. Nothing is submitted here before it is complete.
    uint64_t Copy = 0;
  };
  /// Submit work to follow everything submitted before it. With an image it is
  /// a kernel, run as one region. Never blocks on the root once that runs.
  std::string enqueue(Stream &Q, unique_function<void()> Execute,
                      uint64_t Image = 0);
  bool complete(uint64_t Sequence) const {
    return Completed.load(std::memory_order_acquire) >= Sequence;
  }
  /// Wait for everything up to Sequence: for the OpenMP wait time spinning, if
  /// Spin is set, then asleep.
  void wait(uint64_t Sequence, bool Spin = true);
  /// Wait for something nobody signals: look all the time for the OpenMP wait
  /// time, then now and then.
  void poll(function_ref<bool()> Done);

  /// Whether the caller is a thread of any CPU group. It must not wait for a
  /// root: the root may be running the caller's region.
  bool onGroupThread() const { return Ops.ThreadDeviceNum() >= 0; }

  /// Close admission, finish what was accepted, and join the root. From a
  /// thread of any group it neither waits nor joins, and returns false.
  bool stop();

  /// Run Fn while no region is running or accepted, with new ones held back
  /// until it returns. False, without running it, if the group is busy.
  bool ifIdle(const std::function<void()> &Fn);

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
    unique_function<void()> Execute;
    Stream *Q = nullptr;   // Valid until the job completes.
    bool IsKernel = false; // Runs as a target region, not as plain code.
  };
  /// Counts a thread inside launch() or enqueue(). Giving the count back is its
  /// last access to the root, and stop() waits for every count.
  class CallerRef {
    std::atomic<int> &Callers;

  public:
    explicit CallerRef(std::atomic<int> &Callers) : Callers(Callers) {
      Callers.fetch_add(1, std::memory_order_seq_cst);
    }
    ~CallerRef() { Callers.fetch_sub(1, std::memory_order_release); }
  };

  /// False if the process is ending and the work up to Sequence does not finish
  /// shortly. Another thread submitted it, and it may never end.
  bool finishesAtExit(uint64_t Sequence) const;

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
  void serve();
  void startLocked(); // called with Lock held, returns with Lock held
  void publishLocked();
  void fail(std::string Msg);
  void alertLocked();
  void execute(Job &J);
  void publish(uint64_t Sequence);

  const CPUGroup &Group;
  const std::string Uid;
  RootOps Ops;
  int DeviceNum = -1;
  bool DeviceNumKnown = false;
  std::atomic<bool> Closing{false};
  pthread_cond_t Work;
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
    unsigned Starting = 0; // Launches waiting for the root to start.
    uint64_t LastUse = 0;  // The last accepted launch.
    bool Unloading = false;
  };
  uint64_t NextImage = 0;
  std::unordered_map<uint64_t, ImageState> Images;

  static constexpr size_t CacheLine = 64, RingSize = 64;
  struct alignas(CacheLine) Slot {
    Job Work;
    uint64_t Sequence = 0; // Of the job in Work. Free once that is complete.
  };
  static_assert(sizeof(Slot) == CacheLine);

  void idle();
  bool hasWork() const;

  // A launch is as fast as the cache lines it moves between two CPUs, and the
  // side that waits for a line keeps pulling at it. Each side therefore spins
  // on a line of its own that the other one writes once per job.

  // Launchers only. Lock orders the submissions, and is never held while
  // waiting for the root.
  alignas(CacheLine) pthread_mutex_t Lock;
  uint64_t Issued = 0;
  uint64_t Tail = 0; // The slot of the next job.
  std::atomic<int> Callers{0};

  // Jobs go from here to the root in order. With the ring full, they go to
  // Overflow until the root has emptied it, so a submission never blocks.
  std::array<Slot, RingSize> Ring;
  std::deque<std::pair<uint64_t, Job>> Overflow; // Protected by Lock.

  // Rarely written. The CPU numbers are scheduling hints only: migration can
  // cause one unnecessary yield.
  alignas(CacheLine) std::atomic<bool> Asleep{false};
  std::atomic<bool> SharedCPU{false};
  std::atomic<int> RootCPU{-1};
  std::atomic<unsigned> Waiters{0}; // Threads asleep until a job completes.

  // The root spins on this line: the last job in the ring, and whether it has
  // to take Lock to look at Overflow or at its state.
  alignas(CacheLine) std::atomic<uint64_t> Posted{0};
  std::atomic<bool> Alert{false};

  // Launchers spin on this line: the last job that is complete.
  alignas(CacheLine) std::atomic<uint64_t> Completed{0};
};

} // namespace llvm::offload::plugin::cpugroups

#endif // OFFLOAD_PLUGINS_HOST_CPUGROUPROOT_H

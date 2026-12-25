//===-RTLs/generic-64bit/src/rtl.cpp - Target RTLs Implementation - C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// RTL NextGen for generic 64-bit machine
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(__linux__) && defined(OMPTARGET_DEBUG)
#include <sys/mman.h>
#endif

#include "Shared/CPUDomain.h"
#include "Shared/Debug.h"
#include "Utils/ELF.h"

#if defined(OMPTARGET_HOST_CPU_GROUPS)
#include "CPUGroupISA.h"
#include "CPUGroupLocalMemory.h"
#include "CPUGroupPlatform.h"
#include "CPUGroupRoot.h"
#include <pthread.h>
#endif
#include "CPUGroups.h"
#include "llvm/ADT/ScopeExit.h"
#if defined(_WIN32)
#include "llvm/Support/DynamicLibrary.h"
#else
#include <dlfcn.h>
#endif
#include "GlobalHandler.h"
#include "OffloadAPI.h"
#include "PluginInterface.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/BinaryFormat/Magic.h"
#include "llvm/Frontend/OpenMP/OMPConstants.h"
#include "llvm/Frontend/OpenMP/OMPDeviceConstants.h"
#include "llvm/Frontend/OpenMP/OMPGridValues.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

// The number of devices in this plugin.
#define NUM_DEVICES 4

using namespace llvm::offload::debug;
using llvm::offload::plugin::cpugroups::CPUGroup;
#ifdef OMPTARGET_HOST_CPU_GROUPS
using llvm::offload::plugin::cpugroups::GroupRoot;
#endif

namespace llvm {
namespace offload {
namespace plugin {

#ifdef OMPTARGET_HOST_CPU_GROUPS
/// The core-local memory of a group's CPUs. In builds with debug support, for
/// tests, LIBOMPTARGET_HOST_CPU_GROUP_TEST_MEMORY=<bytes>[:busy] puts ordinary
/// memory in its place: a region per CPU, shared with the CPU's neighbour in
/// the group. With busy it cannot be acquired.
static std::vector<cpugroups::LocalMemoryRegion>
localMemoryRegions(const CPUGroup &Group) {
#if defined(__linux__) && defined(OMPTARGET_DEBUG)
  StringRef Env = getenv("LIBOMPTARGET_HOST_CPU_GROUP_TEST_MEMORY")
                      ? getenv("LIBOMPTARGET_HOST_CPU_GROUP_TEST_MEMORY")
                      : "";
  bool Busy = Env.consume_back(":busy");
  size_t Size = 0;
  if (!Env.empty() && !Env.getAsInteger(10, Size) && Size) {
    std::vector<cpugroups::LocalMemoryRegion> Regions;
    for (size_t I = 0; I < Group.CPUs.size(); ++I) {
      cpugroups::LocalMemoryRegion R;
      R.Size = Size;
      R.HomeCPU = Group.CPUs[I];
      R.Shareable = true;
      R.CPUs.push_back(Group.CPUs[I]);
      if ((I ^ 1) < Group.CPUs.size())
        R.CPUs.push_back(Group.CPUs[I ^ 1]);
      auto Mem = std::make_shared<void *>(nullptr);
      R.Acquire = [=]() -> void * {
        void *P = Busy ? MAP_FAILED
                       : mmap(nullptr, Size, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        return *Mem = P == MAP_FAILED ? nullptr : P;
      };
      R.Release = [=] { munmap(*Mem, Size); };
      Regions.push_back(std::move(R));
    }
    return Regions;
  }
#endif
  return cpugroups::platformLocalMemory(Group);
}

#ifdef OMPTARGET_DEBUG
/// A copy engine for tests. It copies only when a copy is about to complete, at
/// the given query, so that whoever does not wait for it sees old data.
class TestCopyEngine final : public cpugroups::CopyEngine {
  struct Copy {
    void *Dst;
    const void *Src;
    size_t Size;
    unsigned Queries;
  };
  const unsigned Queries;
  const bool Fail;
  std::mutex Lock;
  uint64_t Last = 0;
  std::map<uint64_t, Copy> Copies;

public:
  TestCopyEngine(unsigned Queries, bool Fail) : Queries(Queries), Fail(Fail) {}
  uint64_t start(void *Dst, const void *Src, size_t Size) override {
    if (Size < 4096)
      return 0;
    std::lock_guard<std::mutex> Guard(Lock);
    ODBG(OLDT_DataTransfer) << "test copy engine: " << Size << " bytes";
    Copies[++Last] = {Dst, Src, Size, Queries};
    return Last;
  }
  Status query(uint64_t Ticket) override {
    std::lock_guard<std::mutex> Guard(Lock);
    auto It = Copies.find(Ticket);
    if (It->second.Queries && --It->second.Queries)
      return Status::Running;
    if (!Fail)
      std::memcpy(It->second.Dst, It->second.Src, It->second.Size);
    Copies.erase(It);
    return Fail ? Status::Failed : Status::Done;
  }
  void *allocate(size_t) override { return nullptr; }
  bool free(void *) override { return false; }
};
#endif

/// The copy engine of this process, or null. In builds with debug support, for
/// tests, LIBOMPTARGET_HOST_CPU_GROUP_TEST_COPY=<queries>[:fail] puts one in
/// its place whose copies complete, or fail, at that query.
static cpugroups::CopyEngine *copyEngine() {
#ifdef OMPTARGET_DEBUG
  if (const char *Value = getenv("LIBOMPTARGET_HOST_CPU_GROUP_TEST_COPY")) {
    StringRef Env = Value;
    bool Fail = Env.consume_back(":fail");
    unsigned Queries = 0;
    if (!Env.getAsInteger(10, Queries)) {
      static auto *Engine = new TestCopyEngine(Queries, Fail);
      return Engine;
    }
  }
#endif
  return cpugroups::platformCopyEngine();
}

#endif

/// Forward declarations for all specialized data structures.
struct GenELF64KernelTy;
struct GenELF64DeviceTy;
struct GenELF64PluginTy;

using llvm::endianness;
using namespace error;

/// Class implementing the GenELF64 device images properties.
struct GenELF64DeviceImageTy : public DeviceImageTy {
  /// Create the GenELF64 image with the id and the target image pointer.
  GenELF64DeviceImageTy(int32_t ImageId, GenericDeviceTy &Device,
                        std::unique_ptr<MemoryBuffer> &&TgtImage)
      : DeviceImageTy(ImageId, Device, std::move(TgtImage)) {}

#ifdef _WIN32
  sys::DynamicLibrary Library;
  std::string Path;
#else
  /// Getter and setter for the handle of the loaded image.
  void *getHandle() const { return Handle.get(); }
  void setHandle(void *H) {
    Handle.reset(H, [](void *P) {
      if (dlclose(P))
        REPORT() << "Failed to unload target image: " << dlerror();
    });
  }
  std::shared_ptr<void> pin() const { return Handle; }

private:
  // An ordinary host kernel may still be executing when a worker calls
  // exit(). Keep its code mapped without waiting for that worker.
  std::shared_ptr<void> Handle;
#endif

public:
  uint64_t Serial = 0;
};

/// Class implementing kernel functionalities for GenELF64.
struct GenELF64KernelTy : public GenericKernelTy {
  /// Construct the kernel with a name and an execution mode.
  GenELF64KernelTy(StringRef Name) : GenericKernelTy(Name), Func(nullptr) {}

  /// Initialize the kernel.
  Error initImpl(GenericDeviceTy &Device, DeviceImageTy &Image) override {
    // Functions have zero size.
    GlobalTy Global(getName(), 0);

    // Get the metadata (address) of the kernel function.
    GenericGlobalHandlerTy &GHandler = Device.Plugin.getGlobalHandler();
    if (auto Err = GHandler.getGlobalMetadataFromDevice(Device, Image, Global))
      return Err;

    // Check that the function pointer is valid.
    if (!Global.getPtr())
      return Plugin::error(ErrorCode::INVALID_BINARY,
                           "invalid function for kernel %s", getName());

    // Save the function pointer, and the image a launch keeps loaded.
    Func = reinterpret_cast<KernelTy *>(Global.getPtr());
    auto &Elf = static_cast<GenELF64DeviceImageTy &>(Image);
    KernelImage = Elf.Serial;
#ifndef _WIN32
    HostImage = &Elf;
#endif

    return Plugin::success();
  }

  /// Launch the kernel using the arguments.
  Error launchImpl(GenericDeviceTy &GenericDevice, uint32_t NumThreads[3],
                   uint32_t NumBlocks[3], uint32_t DynBlockMemSize,
                   KernelLaunchArgsTy &LaunchArgs,
                   AsyncInfoWrapperTy &AsyncInfoWrapper,
                   GenericProfilerTy *ProfilerPtr) const override {
    // Cooperative kernel launch is not supported for host
    if (LaunchArgs.Flags.Cooperative)
      return Plugin::error(ErrorCode::UNSUPPORTED,
                           "cooperative kernel launch not supported for host");
    return launchOn(GenericDevice, LaunchArgs, AsyncInfoWrapper);
  }

  /// Return maximum block size for maximum occupancy
  Expected<uint64_t> maxGroupSize(GenericDeviceTy &Device,
                                  uint64_t DynamicMemSize) const override {
    return Plugin::error(
        ErrorCode::UNSUPPORTED,
        "occupancy calculations are not implemented for the host device");
  }

private:
  /// Run the kernel on the launching thread, or on a CPU group's root.
  Error launchOn(GenericDeviceTy &Device, KernelLaunchArgsTy &Args,
                 AsyncInfoWrapperTy &Async) const;

  /// Host kernel arguments are defined as an array of pointers, one per
  /// argument, each pointing to that argument's storage.
  using KernelTy = void(void **);
  /// The kernel function to execute.
  KernelTy *Func;
  /// The image that holds Func.
  uint64_t KernelImage = 0;
#ifndef _WIN32
  GenELF64DeviceImageTy *HostImage = nullptr;
#endif

  Error launchHost(void **Args) const {
#ifndef _WIN32
    auto Pin = HostImage->pin();
#endif
    Func(Args);
    return Plugin::success();
  }
};

/// Class implementing the device functionalities for GenELF64.
struct GenELF64DeviceTy : public GenericDeviceTy {
  /// Create the device with a specific id.
  GenELF64DeviceTy(GenericPluginTy &Plugin, int32_t DeviceId,
                   int32_t NumDevices, const CPUGroup *Group)
      : GenericDeviceTy(Plugin, DeviceId, NumDevices, GenELF64GridValues),
        Group(Group) {}

  ~GenELF64DeviceTy() {}

  /// Initialize the device. A CPU-group device is found by its UID, which
  /// names the group.
  Error initImpl(GenericPluginTy &Plugin,
                 GenericProfilerTy *ProfilerPtr) override {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Group) {
      setDeviceUidFromVendorUid("cpugroup-" + Group->Name);
      const kmp_cpu_domain_interface_t &T = *getCPUDomainInterface();
      LocalMem = std::make_unique<cpugroups::LocalMemory>(
          localMemoryRegions(*Group),
          hasCPULocalMemory(T) ? T.set_local_memory : nullptr);
      Root = std::make_unique<GroupRoot>(*Group, getDeviceUid(), rootOps());
      Engine = copyEngine();
      // The root, not this device: both can outlive it (see deinitImpl).
      LocalMem->setIfIdle([R = Root.get()](const std::function<void()> &Fn) {
        return R->ifIdle(Fn);
      });
    }
#endif
    return Plugin::success();
  }

#ifdef OMPTARGET_HOST_CPU_GROUPS
  /// The root of this device's CPU group, or null for a stock host device.
  GroupRoot *getRoot() const { return Root.get(); }

  /// CPU-group devices run only ELF images, and only images their CPUs and
  /// the CPUs that load them can run: a bitcode image would be compiled and
  /// loaded without any check of the group's CPUs.
  Error checkImageBeforeLoad(StringRef Image) override;
#endif

  /// Unload the binary image.
  Error unloadBinaryImpl(DeviceImageTy *Image) override {
    auto Elf = static_cast<GenELF64DeviceImageTy *>(Image);
#ifdef OMPTARGET_HOST_CPU_GROUPS
    // A fork child that calls exit() runs the exit handlers it inherited.
    // Leave the image mapped and report nothing: the exit handlers already
    // destroyed what an error would reach.
    if (GroupRoot::inForkChild() && GroupRoot::processExiting())
      return Plugin::success();
    if (GroupRoot::inForkChild())
      return Plugin::error(
          ErrorCode::UNSUPPORTED,
          "CPU-group devices are not available in a child process before exec");
    // Wait for launches still using the image, but never on a thread of a
    // group: its own region may be one of them.
    if (Root && !Root->unloadImage(Elf->Serial)) {
      // exit() inside a group region: the region still holds the image and
      // the process is ending. Leave the image mapped and report nothing; an
      // error here would reach state the exit handlers already destroyed.
      if (GroupRoot::processExiting())
        return Plugin::success();
      return Plugin::error(ErrorCode::BACKEND_FAILURE,
                           "CPU group '%s': an image in use cannot be "
                           "unloaded from a thread of a CPU group",
                           Group->Name.c_str());
    }
#endif
#ifdef _WIN32
    sys::DynamicLibrary::closeLibrary(Elf->Library);
    sys::fs::remove(Elf->Path);
#endif
    Plugin.free(Elf);
    return Plugin::success();
  }

  /// Deinitialize the device: stop its group's root, if any. From a thread
  /// of a group the root is left running, never joined.
  Error deinitImpl() override {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Root && !Root->stop()) {
      (void)Root.release();
      (void)LocalMem.release();
    }
    if (LocalMem)
      LocalMem->retire();
    LocalMem.reset();
    Root.reset();
#endif
    return Plugin::success();
  }

  /// See GenericDeviceTy::getComputeUnitKind().
  std::string getComputeUnitKind() const override { return "generic-64bit"; }

  /// Construct the kernel for a specific image on the device.
  Expected<GenericKernelTy &> constructKernel(StringRef Name) override {
    // Allocate and construct the kernel.
    GenELF64KernelTy *GenELF64Kernel = Plugin.allocate<GenELF64KernelTy>();
    if (!GenELF64Kernel)
      return Plugin::error(ErrorCode::OUT_OF_RESOURCES,
                           "failed to allocate memory for GenELF64 kernel");

    new (GenELF64Kernel) GenELF64KernelTy(Name);

    return *GenELF64Kernel;
  }

  /// Set the current context to this device, which is a no-op.
  Error setContext() override { return Plugin::success(); }

  /// Load the binary image into the device and allocate an image object.
  Expected<DeviceImageTy *>
  loadBinaryImpl(std::unique_ptr<MemoryBuffer> &&TgtImage, int32_t ImageId,
                 PluginContextTy * /*Context*/) override {
    // Allocate and initialize the image object.
    GenELF64DeviceImageTy *Image = Plugin.allocate<GenELF64DeviceImageTy>();
    new (Image) GenELF64DeviceImageTy(ImageId, *this, std::move(TgtImage));

    scope_exit FreeImage([&] { Plugin.free(Image); });
    SmallString<128> TmpFileName;
    int TmpFileFd;
    if (auto EC = llvm::sys::fs::createTemporaryFile("tmpfile", "tmp",
                                                     TmpFileFd, TmpFileName))
      return Plugin::error(
          ErrorCode::HOST_IO,
          "failed to create tmpfile for loading target image: %s",
          EC.message().c_str());

    scope_exit RemoveFile([&] { sys::fs::remove(TmpFileName); });

    // Write the image into the temporary file.
    llvm::raw_fd_ostream TmpFile(TmpFileFd, /*shouldClose=*/true);
    TmpFile.write(static_cast<const char *>(Image->getStart()),
                  Image->getSize());
    TmpFile.close();

    if (TmpFile.has_error()) {
      TmpFile.clear_error();
      return Plugin::error(ErrorCode::HOST_IO,
                           "failed to write target image to tmpfile %s",
                           TmpFileName.c_str());
    }

#ifdef _WIN32
    std::string Msg;
    Image->Library = sys::DynamicLibrary::getLibrary(TmpFileName.c_str(), &Msg);
    if (!Image->Library.isValid())
      return Plugin::error(ErrorCode::INVALID_BINARY,
                           "failed to load target image: %s", Msg.c_str());
    // Windows keeps a loaded image open until the last handle is closed.
    Image->Path = TmpFileName.str().str();
    RemoveFile.release();
#else
    // Load the temporary file as a dynamic library, with the flags
    // llvm::sys::DynamicLibrary uses.
    void *Handle = dlopen(TmpFileName.c_str(),
                          RTLD_LAZY | (Group ? RTLD_LOCAL : RTLD_GLOBAL));
    if (!Handle) {
      const char *Msg = dlerror();
      return Plugin::error(ErrorCode::INVALID_BINARY,
                           "failed to load target image: %s",
                           Msg ? Msg : "unknown error");
    }
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Root) {
      Image->Serial = Root->registerImage();
      if (!Image->Serial) {
        dlclose(Handle);
        return Plugin::error(ErrorCode::BACKEND_FAILURE,
                             "cannot register CPU group image");
      }
    }
#endif
    Image->setHandle(Handle);
#endif
    FreeImage.release();

    return Image;
  }

  /// Allocate memory that std::free can release, unless a copy engine has some.
  Expected<void *> allocate(size_t Size, ol_alloc_type_t Kind,
                            size_t /* Alignment */) override {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Group && GroupRoot::inForkChild())
      return Plugin::error(ErrorCode::UNSUPPORTED,
                           "CPU-group devices are unavailable before exec");
#endif
    if (Size == 0)
      return nullptr;

    void *MemAlloc = nullptr;
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Engine && (MemAlloc = Engine->allocate(Size)))
      return MemAlloc;
#endif
    switch (Kind) {
    case OL_ALLOC_TYPE_DEVICE:
    case OL_ALLOC_TYPE_HOST:
    case OL_ALLOC_TYPE_MANAGED:
#ifdef OMPTARGET_HOST_CPU_GROUPS
      // Cores with vectors of 1024 bits can need twice as long for addresses
      // that are not aligned to them.
      if (Group) {
        if (posix_memalign(&MemAlloc, /*Alignment=*/128, Size))
          MemAlloc = nullptr;
        break;
      }
#endif
      MemAlloc = std::malloc(Size);
      break;
    default:
      llvm_unreachable("unexpected allocation type");
    }
    return MemAlloc;
  }

  /// Free the memory.
  Error free(void *TgtPtr, ol_alloc_type_t Kind) override {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    // A fork child must not ask the engine whose memory this is. Leave it.
    if (Engine && (GroupRoot::inForkChild() || Engine->free(TgtPtr)))
      return Plugin::success();
#endif
    std::free(TgtPtr);
    return Plugin::success();
  }

  /// This plugin does nothing to lock buffers. Do not return an error, just
  /// return the same pointer as the device pointer.
  Expected<void *> dataLockImpl(void *HstPtr, int64_t Size) override {
    return HstPtr;
  }

  /// Nothing to do when unlocking the buffer.
  Error dataUnlockImpl(void *HstPtr) override { return Plugin::success(); }

  /// Indicate that the buffer is not pinned.
  Expected<bool> isPinnedPtrImpl(void *HstPtr, void *&BaseHstPtr,
                                 void *&BaseDevAccessiblePtr,
                                 size_t &BaseSize) const override {
    return false;
  }

#ifdef OMPTARGET_HOST_CPU_GROUPS
  /// Complete the copy that the engine does for this stream, if any. The caller
  /// holds the mutex of the queue. False if it still runs and Wait is not set.
  Expected<bool> finishCopy(GroupRoot::Stream &Q, bool Wait) {
    using Status = cpugroups::CopyEngine::Status;
    if (!Q.Copy)
      return true;
    Status S = Engine->query(Q.Copy);
    if (S == Status::Running && !Wait)
      return false;
    if (S == Status::Running)
      Root->poll(
          [&] { return (S = Engine->query(Q.Copy)) != Status::Running; });
    Q.Copy = 0;
    if (S == Status::Failed)
      return Plugin::error(ErrorCode::BACKEND_FAILURE,
                           "CPU group '%s': the copy engine failed to copy",
                           Group->Name.c_str());
    return true;
  }

  Error submit(AsyncInfoWrapperTy &Async, unique_function<void()> Work,
               uint64_t Image = 0, bool MayInline = false) {
    auto *Info = static_cast<__tgt_async_info *>(Async);
    std::lock_guard<std::mutex> Guard(Info->Mutex);
    auto *Q = Async.getQueueAs<GroupRoot::Stream *>();
    assert(Q && "missing group stream");
    if (auto Err = finishCopy(*Q, /*Wait=*/true).takeError())
      return Err;
    // A region cannot hand anything to its root, which runs the region. All
    // groups share one address space, so its threads can copy and fill.
    MayInline |= !Image && Root->onGroupThread();
    // Serialize the idle check and the copy with other submissions to this
    // stream. Otherwise a later kernel could run before the copy finishes.
    if (MayInline && Root->complete(Q->Last.load(std::memory_order_acquire))) {
      Work();
      return Plugin::success();
    }
    auto Msg = Root->enqueue(*Q, std::move(Work), Image);
    if (!Msg.empty())
      return Plugin::error(ErrorCode::BACKEND_FAILURE, "%s", Msg.c_str());
    return Plugin::success();
  }
#endif

  /// Submit data to the device (host to device transfer).
  Error dataSubmitImpl(void *TgtPtr, const void *HstPtr, int64_t Size,
                       AsyncInfoWrapperTy &AsyncInfoWrapper,
                       GenericProfilerTy *ProfilerPtr) override {
    return copy(TgtPtr, HstPtr, Size, AsyncInfoWrapper);
  }

#ifdef OMPTARGET_HOST_CPU_GROUPS
  /// Copy to an aligned address, whatever malloc() returned: on CPUs with long
  /// vectors, stores that cross cache lines are slower than such loads.
  static void copyAligned(void *Dst, const void *Src, size_t Size) {
    size_t Head =
        std::min<size_t>(Size, -reinterpret_cast<uintptr_t>(Dst) % 64);
    std::memcpy(Dst, Src, Head);
    std::memcpy(static_cast<char *>(Dst) + Head,
                static_cast<const char *>(Src) + Head, Size - Head);
  }
#endif

  Error copy(void *Dst, const void *Src, int64_t Size,
             AsyncInfoWrapperTy &Async) {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Engine && Async.hasQueue() && !GroupRoot::inForkChild()) {
      auto *Info = static_cast<__tgt_async_info *>(Async);
      std::lock_guard<std::mutex> Guard(Info->Mutex);
      auto &Q = *Async.getQueueAs<GroupRoot::Stream *>();
      if (auto Err = finishCopy(Q, /*Wait=*/true).takeError())
        return Err;
      // The engine knows nothing of the work this copy may have to follow.
      if (Root->complete(Q.Last.load(std::memory_order_acquire)) &&
          (Q.Copy = Engine->start(Dst, Src, Size)))
        return Plugin::success();
    }
    // A small transfer costs less than a hand-off, so do it here unless it has
    // to follow work of this queue. For larger ones the group's own CPUs then
    // are the first to touch new pages.
    if (Root && Async.hasQueue())
      return submit(
          Async, [=] { copyAligned(Dst, Src, Size); }, /*Image=*/0,
          /*MayInline=*/Size < 4096);
#endif
    std::memcpy(Dst, Src, Size);
    return Plugin::success();
  }

  /// Retrieve data from the device (device to host transfer).
  Error dataRetrieveImpl(void *HstPtr, const void *TgtPtr, int64_t Size,
                         AsyncInfoWrapperTy &AsyncInfoWrapper,
                         GenericProfilerTy *ProfilerPtr) override {
    return copy(HstPtr, TgtPtr, Size, AsyncInfoWrapper);
  }

  Error dataMemcpyImpl(void *DstPtr, const void *SrcPtr, int64_t Size,
                       AsyncInfoWrapperTy &AsyncInfoWrapper) override {
    return copy(DstPtr, SrcPtr, Size, AsyncInfoWrapper);
  }

  /// Exchange data between two devices within the plugin. This function is not
  /// supported in this plugin.
  Error dataExchangeImpl(const void *SrcPtr, GenericDeviceTy &DstGenericDevice,
                         void *DstPtr, int64_t Size,
                         AsyncInfoWrapperTy &AsyncInfoWrapper,
                         GenericProfilerTy *ProfilerPtr) override {
    return copy(DstPtr, SrcPtr, Size, AsyncInfoWrapper);
  }

  Error dataFillImpl(void *TgtPtr, const void *PatternPtr, int64_t PatternSize,
                     int64_t Size,
                     AsyncInfoWrapperTy &AsyncInfoWrapper) override {
    auto Fill = [=](const char *Pattern) {
      if (PatternSize == 1)
        std::memset(TgtPtr, *Pattern, Size);
      else
        for (int64_t Step = 0; Step < Size; Step += PatternSize)
          std::memcpy(static_cast<char *>(TgtPtr) + Step, Pattern, PatternSize);
    };
    auto *Bytes = static_cast<const char *>(PatternPtr);
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Root && AsyncInfoWrapper.hasQueue())
      return submit(AsyncInfoWrapper,
                    [Fill, Pattern = std::string(Bytes, PatternSize)] {
                      Fill(Pattern.data());
                    });
#endif
    Fill(Bytes);
    return Plugin::success();
  }

  Error synchronizeImpl(__tgt_async_info &Info, bool Release) override {
    return finish(Info, Release, nullptr);
  }

  Error queryAsyncImpl(__tgt_async_info &Info, bool Release,
                       bool *Completed) override {
    bool Done = false;
    auto Err = finish(Info, Release, &Done);
    if (Completed)
      *Completed = Done;
    return Err;
  }

  Error finish(__tgt_async_info &Info, bool Release, bool *Poll) {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Root && Info.Queue) {
      auto *Q = static_cast<GroupRoot::Stream *>(Info.Queue);
      uint64_t Last = Q->Last.load(std::memory_order_acquire);
      if (Poll && !Root->complete(Last))
        return Plugin::success();
      Root->wait(Last);
      auto Copied = finishCopy(*Q, /*Wait=*/!Poll);
      if (Copied && !*Copied)
        return Plugin::success();
      int Rc = Q->Error.load(std::memory_order_relaxed);
      if (Release) {
        delete Q;
        Info.Queue = nullptr;
      }
      if (!Copied)
        return Copied.takeError();
      if (Rc)
        return Plugin::error(ErrorCode::BACKEND_FAILURE,
                             "libomp could not run the region (%d)", Rc);
    }
#endif
    if (Poll)
      *Poll = true;
    return Plugin::success();
  }

  Error enqueueHostCallImpl(void (*Callback)(void *), void *UserData,
                            AsyncInfoWrapperTy &AsyncInfo) override {
    // A host callback must retain the caller's host context.
    if (AsyncInfo.hasQueue())
      if (auto Err = synchronize(AsyncInfo, false))
        return Err;
    Callback(UserData);
    return Plugin::success();
  }

#ifdef OMPTARGET_HOST_CPU_GROUPS
  struct GroupEvent {
    GroupRoot *Owner;
    uint64_t Sequence = 0;
  };
#endif

  Error createEventImpl(void **Event, bool EnableProfiling) override {
    *Event = nullptr;
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Root)
      *Event = new GroupEvent{Root.get()};
#endif
    return Plugin::success();
  }
  Error destroyEventImpl(void *Event, bool EnableProfiling) override {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    delete static_cast<GroupEvent *>(Event);
#endif
    return Plugin::success();
  }
  Error recordEventImpl(void *Event, AsyncInfoWrapperTy &Async,
                        bool EnableProfiling) override {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Event && Async.hasQueue()) {
      auto *Info = static_cast<__tgt_async_info *>(Async);
      std::lock_guard<std::mutex> Guard(Info->Mutex);
      auto &Q = *Async.getQueueAs<GroupRoot::Stream *>();
      // An event stands for jobs of the root only.
      if (auto Err = finishCopy(Q, /*Wait=*/true).takeError())
        return Err;
      static_cast<GroupEvent *>(Event)->Sequence = Q.Last.load();
    }
#endif
    return Plugin::success();
  }
  Error waitEventImpl(void *Event, AsyncInfoWrapperTy &Async) override {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Event) {
      auto &E = *static_cast<GroupEvent *>(Event);
      if (E.Owner != Root.get() || !Async.hasQueue())
        return syncEventImpl(Event);
      // Within a group the FIFO already orders future submissions. Include
      // the recorded operation even if the caller only queries this queue.
      auto *Info = static_cast<__tgt_async_info *>(Async);
      std::lock_guard<std::mutex> Guard(Info->Mutex);
      auto &Last = Async.getQueueAs<GroupRoot::Stream *>()->Last;
      Last.store(std::max(Last.load(), E.Sequence));
    }
#endif
    return Plugin::success();
  }
  Expected<bool> hasPendingWorkImpl(AsyncInfoWrapperTy &Async) override {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Root && Async.hasQueue()) {
      auto *Info = static_cast<__tgt_async_info *>(Async);
      std::lock_guard<std::mutex> Guard(Info->Mutex);
      auto &Q = *Async.getQueueAs<GroupRoot::Stream *>();
      auto Copied = finishCopy(Q, /*Wait=*/false);
      if (!Copied)
        return Copied.takeError();
      return !*Copied || !Root->complete(Q.Last);
    }
#endif
    return false;
  }
  Expected<bool> isEventCompleteImpl(void *Event,
                                     AsyncInfoWrapperTy &Async) override {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Event) {
      auto &E = *static_cast<GroupEvent *>(Event);
      return E.Owner->complete(E.Sequence);
    }
#endif
    return true;
  }
  Error syncEventImpl(void *Event) override {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (Event) {
      auto &E = *static_cast<GroupEvent *>(Event);
      E.Owner->wait(E.Sequence);
    }
#endif
    return Plugin::success();
  }
  Expected<float> getEventElapsedTimeImpl(void *StartEventPtr,
                                          void *EndEventPtr) override {
    return 0.0f;
  }

  /// Print information about the device.
  Expected<bool> isAccessiblePtrImpl(const void *, size_t) override {
    // All group CPUs share the process address space. Explicit mappings
    // retain normal copy semantics unless the program requests USM.
    return Group != nullptr;
  }

  Expected<InfoTreeNode> obtainInfoImpl() override {
    constexpr auto uint32_max = std::numeric_limits<uint32_t>::max();
    InfoTreeNode Info;
    Info.add("Device Type", "Generic-elf-64bit");
    Info.add("Product Name", Group ? Group->Name : "Host", "",
             DeviceInfo::PRODUCT_NAME);
    Info.add("Vendor", "Unknown", "", DeviceInfo::VENDOR);
    Info.add("Vendor ID", 1, "", DeviceInfo::VENDOR_ID);
    Info.add("Device Name", Group ? Group->Name : "Host Offload Device", "",
             DeviceInfo::NAME);
    Info.add("Driver Version", "Unknown", "", DeviceInfo::DRIVER_VERSION);
    Info.add("Number of total EUs", Group ? Group->CPUs.size() : 1, "",
             DeviceInfo::NUM_COMPUTE_UNITS);
    Info.add("Max memory clock frequency (MHz)",
             std::numeric_limits<uintptr_t>::digits, "",
             DeviceInfo::MEMORY_CLOCK_RATE);
    Info.add("Max clock frequency (MHz)",
             std::numeric_limits<uintptr_t>::digits, "",
             DeviceInfo::MAX_CLOCK_FREQUENCY);
    Info.add("Memory Address Size", std::numeric_limits<uintptr_t>::digits,
             "bits", DeviceInfo::ADDRESS_BITS);
    // The host has no work group shared memory.
    Info.add("Local memory size (bytes)", 0, "",
             DeviceInfo::WORK_GROUP_LOCAL_MEM_SIZE);
    Info.add("Global memory size (bytes)", 1, "", DeviceInfo::GLOBAL_MEM_SIZE);
    Info.add("Max Memory Allocation Size (bytes)", 1, "",
             DeviceInfo::MAX_MEM_ALLOC_SIZE);
    Info.add("Max Group size", 1, "", DeviceInfo::MAX_WORK_GROUP_SIZE);
    Info.add("Number of Lanes", 1, "", DeviceInfo::NUM_LANES);
    auto &MaxGroupSize =
        *Info.add("Workgroup Max Size per Dimension", std::monostate{}, "",
                  DeviceInfo::MAX_WORK_GROUP_SIZE_PER_DIMENSION);
    MaxGroupSize.add("x", 1);
    MaxGroupSize.add("y", 1);
    MaxGroupSize.add("z", 1);
    Info.add("Maximum Grid Dimensions", uint32_max, "",
             DeviceInfo::MAX_WORK_SIZE);
    auto &MaxSize = *Info.add("Grid Size per Dimension", std::monostate{}, "",
                              DeviceInfo::MAX_WORK_SIZE_PER_DIMENSION);
    MaxSize.add("x", uint32_max);
    MaxSize.add("y", uint32_max);
    MaxSize.add("z", uint32_max);

    ol_device_fp_capability_flags_t FPFlags =
        OL_DEVICE_FP_CAPABILITY_FLAG_CORRECTLY_ROUNDED_DIVIDE_SQRT |
        OL_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_NEAREST |
        OL_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_ZERO |
        OL_DEVICE_FP_CAPABILITY_FLAG_ROUND_TO_INF |
        OL_DEVICE_FP_CAPABILITY_FLAG_INF_NAN |
        OL_DEVICE_FP_CAPABILITY_FLAG_DENORM | OL_DEVICE_FP_CAPABILITY_FLAG_FMA;

    Info.add("Single FP Support", true, "", DeviceInfo::SINGLE_FP_SUPPORT);
    Info.add("Single FP Capabilities", FPFlags, "",
             DeviceInfo::SINGLE_FP_CONFIG);

    Info.add("Double FP Support", true, "", DeviceInfo::DOUBLE_FP_SUPPORT);
    Info.add("Double FP Capabilities", FPFlags, "",
             DeviceInfo::DOUBLE_FP_CONFIG);

    Info.add("Half FP Support", false, "", DeviceInfo::HALF_FP_SUPPORT);
    Info.add("Half FP Capabilities", ol_device_fp_capability_flags_t{0}, "",
             DeviceInfo::HALF_FP_CONFIG);

    return Info;
  }

  Error getDeviceMemorySize(uint64_t &DSize) override {
    DSize = 1;
    return Plugin::success();
  }

  /// Getters and setters for stack size and heap size not relevant.
  Error getDeviceStackSize(uint64_t &Value) override {
    Value = 0;
    return Plugin::success();
  }
  Error setDeviceStackSize(uint64_t Value) override {
    return Plugin::success();
  }

private:
#ifdef OMPTARGET_HOST_CPU_GROUPS
  cpugroups::RootOps rootOps() const;
  std::unique_ptr<GroupRoot> Root;
  std::unique_ptr<cpugroups::LocalMemory> LocalMem;
  /// Set for CPU groups only, and only if there is one.
  cpugroups::CopyEngine *Engine = nullptr;
#endif

  /// The CPU group this device runs on, or null for a stock host device.
  [[maybe_unused]] const CPUGroup *Group;

  /// Grid values for Generic ELF64 plugins.
  static constexpr llvm::omp::GV GenELF64GridValues = {
      1, // GV_Slot_Size
      1, // GV_Warp_Size
      1, // GV_Max_Teams
      1, // GV_Default_Num_Teams
      1, // GV_SimpleBufferSize
      1, // GV_Max_WG_Size
      1, // GV_Default_WG_Size
  };
};

class GenELF64GlobalHandlerTy final : public GenericGlobalHandlerTy {
public:
  Error getGlobalMetadataFromDevice(GenericDeviceTy &GenericDevice,
                                    DeviceImageTy &Image,
                                    GlobalTy &DeviceGlobal) override {
    const char *GlobalName = DeviceGlobal.getName().data();
    GenELF64DeviceImageTy &GenELF64Image =
        static_cast<GenELF64DeviceImageTy &>(Image);

    // Get the address of the symbol in the loaded image.
#ifdef _WIN32
    void *Addr = GenELF64Image.Library.getAddressOfSymbol(GlobalName);
#else
    void *Addr = dlsym(GenELF64Image.getHandle(), GlobalName);
#endif
    if (Addr == nullptr) {
      return Plugin::error(ErrorCode::NOT_FOUND, "failed to load global '%s'",
                           GlobalName);
    }

    // Save the pointer to the symbol.
    DeviceGlobal.setPtr(Addr);

    return Plugin::success();
  }
};

struct GenELF64PluginContextTy final : public PluginContextTy {
  using PluginContextTy::PluginContextTy;

  Error initAsyncInfoImpl(GenericDeviceTy &Device,
                          AsyncInfoWrapperTy &Async) override {
#ifdef OMPTARGET_HOST_CPU_GROUPS
    if (static_cast<GenELF64DeviceTy &>(Device).getRoot())
      static_cast<__tgt_async_info *>(Async)->Queue = new GroupRoot::Stream;
#endif
    return Plugin::success();
  }
};

/// Class implementing the plugin functionalities for GenELF64.
struct GenELF64PluginTy final : public GenericPluginTy {
  /// Create the GenELF64 plugin.
  GenELF64PluginTy() : GenericPluginTy(getTripleArch()) {}

  /// This class should not be copied.
  GenELF64PluginTy(const GenELF64PluginTy &) = delete;
  GenELF64PluginTy(GenELF64PluginTy &&) = delete;
  GenELF64PluginTy &operator=(const GenELF64PluginTy &) = delete;
  GenELF64PluginTy &operator=(GenELF64PluginTy &&) = delete;
  ~GenELF64PluginTy() = default;
  /// Initialize the plugin and return the number of devices.
  Expected<int32_t> initImpl() override {
    const char *Groups = std::getenv(cpugroups::GroupsEnvVar);
    if (!Groups || !*Groups) {
      ODBG(OLDT_Init) << "GenELF64 plugin detected " << ODBG_IF_LEVEL(2)
                      << NUM_DEVICES << " " << ODBG_RESET_LEVEL() << "devices";
      return NUM_DEVICES;
    }

    // A refused variable gives no device, never the stock devices: a program
    // that asked for groups must not run on CPUs it did not name.
    GroupsRequested = true;
    if (auto Err = initGroups(Groups)) {
      REPORT() << toString(std::move(Err));
      CPUGroups.clear();
      return 0;
    }
    return CPUGroups.size();
  }

  /// Deinitialize the plugin.
  Error deinitImpl() override { return Plugin::success(); }

  /// Creates a generic ELF device; device I runs CPU group I if groups are
  /// set.
  GenericDeviceTy *createDevice(GenericPluginTy &Plugin, int32_t DeviceId,
                                int32_t NumDevices) override {
    const CPUGroup *Group =
        GroupsRequested ? &CPUGroups[static_cast<size_t>(DeviceId)] : nullptr;
    return new GenELF64DeviceTy(Plugin, DeviceId, NumDevices, Group);
  }

  /// The reason a group device must not load an ELF image, or an empty
  /// string if it may. Every check runs before anything of the image is
  /// loaded, so none of its constructors or resolvers runs on a refusal.
  std::string groupImageRefusal(uint32_t DeviceId, StringRef Image) const {
#if defined(__riscv) && defined(OMPTARGET_HOST_CPU_GROUPS)
    const CPUGroup &Group = CPUGroups[DeviceId];
    auto NeedsOrErr = cpugroups::riscvImageNeeds(Image, HostFloatABI);
    if (!NeedsOrErr)
      return "CPU group '" + Group.Name +
             "' refuses an image: " + toString(NeedsOrErr.takeError());
    std::string Msg = cpugroups::riscvGroupCoversHost(
        Group.Name, GroupISA[DeviceId], HostISA);
    if (Msg.empty())
      Msg = cpugroups::riscvAdmit(*NeedsOrErr, Group.Name, GroupISA[DeviceId],
                                  HostISA);
    return Msg;
#else
    // On x86-64 and AArch64 Linux guarantees one feature set for all CPUs,
    // so a group adds no difference and the stock check applies.
    (void)DeviceId;
    (void)Image;
    return "";
#endif
  }

  /// Images for groups are checked against the group's CPUs before load.
  Expected<bool> isELFCompatible(uint32_t DeviceId,
                                 StringRef Image) const override {
#if _WIN32
    return false;
#else
    if (!GroupsRequested)
      return true;
    std::string Msg = groupImageRefusal(DeviceId, Image);
    if (Msg.empty())
      return true;
    REPORT() << Msg;
    return false;
#endif // _WIN32
  }

  /// CPU-group devices accept only ELF images (see checkImageBeforeLoad).
  Expected<bool> isBitcodeCompatible(uint32_t DeviceId) const override {
    if (!GroupsRequested)
      return true;
    REPORT() << "CPU group '" << CPUGroups[DeviceId].Name
             << "' accepts only ELF images; a bitcode image is refused";
    return false;
  }

  Expected<std::unique_ptr<PluginContextTy>>
  createPluginContext(llvm::ArrayRef<GenericDeviceTy *> Devices) override {
    return std::make_unique<GenELF64PluginContextTy>(*this, Devices);
  }

  /// Creates a generic global handler.
  GenericGlobalHandlerTy *createGlobalHandler() override {
    return new GenELF64GlobalHandlerTy();
  }

  /// Get the ELF code to recognize the compatible binary images.
  uint16_t getMagicElfBits() const override {
    return utils::elf::getTargetMachine();
  }

  /// This plugin does not support exchanging data between two devices.
  bool isDataExchangable(int32_t SrcDeviceId, int32_t DstDeviceId) override {
    return true;
  }

  Triple::ArchType getTripleArch() const override {
#if defined(__x86_64__)
    return llvm::Triple::x86_64;
#elif defined(__s390x__)
    return llvm::Triple::systemz;
#elif defined(__aarch64__)
    if constexpr (endianness::native == endianness::little)
      return llvm::Triple::aarch64;
    else
      return llvm::Triple::aarch64_be;
#elif defined(__powerpc64__)
    if constexpr (endianness::native == endianness::little)
      return llvm::Triple::ppc64le;
    else
      return llvm::Triple::ppc64;
#elif defined(__riscv) && (__riscv_xlen == 64)
    return llvm::Triple::riscv64;
#elif defined(__loongarch__) && (__loongarch_grlen == 64)
    return llvm::Triple::loongarch64;
#else
    return llvm::Triple::UnknownArch;
#endif
  }

  const char *getName() const override { return GETNAME(TARGET_NAME); }

private:
  /// Validate LIBOMPTARGET_HOST_CPU_GROUPS and fill CPUGroups.
  Error initGroups(StringRef Value) {
#ifndef OMPTARGET_HOST_CPU_GROUPS
    return Plugin::error(ErrorCode::UNSUPPORTED,
                         "%s: CPU groups unavailable in this build",
                         cpugroups::GroupsEnvVar);
#else
    const kmp_cpu_domain_interface_t *Table = getCPUDomainInterface();
    if (!Table || !usesOneSharedRuntime(*Table))
      return Plugin::error(ErrorCode::UNSUPPORTED,
                           "%s needs the shared libomp this program uses, "
                           "with CPU-domain support",
                           cpugroups::GroupsEnvVar);
    // Initialize libomp on this host thread. Hidden helper threads are left
    // to libomp: only host threads ever start them.
    if (int Rc = Table->prepare())
      return Plugin::error(ErrorCode::BACKEND_FAILURE,
                           "%s: libomp refused to prepare CPU domains (%d)",
                           cpugroups::GroupsEnvVar, Rc);
    auto Possible =
        cpugroups::readSysCPUList("/sys/devices/system/cpu/possible");
    if (!Possible)
      return Possible.takeError();
    auto Online = cpugroups::readSysCPUList("/sys/devices/system/cpu/online");
    if (!Online)
      return Online.takeError();
    // Authorization is per CPU: libomp's start-up set, which does not depend
    // on how this thread is bound, or a CPU the platform admits.
    auto Allowed = [Table](int CPU) { return Table->cpu_allowed(CPU) == 1; };
    cpugroups::CPUFacts Facts{std::move(*Possible), std::move(*Online), Allowed,
                              cpugroups::platformAdmittedCPUs()};
    auto GroupsOrErr = cpugroups::parseGroups(Value, Facts);
    if (!GroupsOrErr)
      return GroupsOrErr.takeError();
#if defined(__riscv)
    // RISC-V CPUs of one machine can differ in extensions and vector length,
    // so images are checked against what the kernel reports for each group
    // and for the CPUs that load them (the start-up set).
    std::vector<int> Startup;
    for (int CPU : Facts.Possible)
      if (Allowed(CPU))
        Startup.push_back(CPU);
    auto HostOrErr = cpugroups::riscvProbe(Startup);
    if (!HostOrErr)
      return HostOrErr.takeError();
    HostISA = *HostOrErr;
    HostISA.PlatformExtensions = cpugroups::platformExtensions(Startup);
    if (HostISA.ImaExt0 & (1ULL << 2)) {
      auto VLenOrErr = cpugroups::riscvMinVLen(Startup);
      if (!VLenOrErr)
        return VLenOrErr.takeError();
      HostISA.VLen = *VLenOrErr;
    }
    for (const CPUGroup &Group : *GroupsOrErr) {
      auto ISAOrErr = cpugroups::riscvProbe(Group.CPUs);
      if (!ISAOrErr)
        return ISAOrErr.takeError();
      // The platform knows the vector length of CPUs it admits. A group of
      // start-up CPUs only can be measured like the start-up set.
      ISAOrErr->VLen = cpugroups::platformVectorBits(Group);
      ISAOrErr->PlatformExtensions = cpugroups::platformExtensions(Group.CPUs);
      bool AllStartup =
          llvm::none_of(Group.Admitted, [](unsigned char A) { return A != 0; });
      if (!ISAOrErr->VLen && AllStartup && (ISAOrErr->ImaExt0 & (1ULL << 2))) {
        auto VLenOrErr = cpugroups::riscvMinVLen(Group.CPUs);
        if (!VLenOrErr)
          return VLenOrErr.takeError();
        ISAOrErr->VLen = *VLenOrErr;
      }
      GroupISA.push_back(*ISAOrErr);
    }
#endif
    CPUGroups = std::move(*GroupsOrErr);
#if defined(__riscv) && defined(OMPTARGET_HOST_CPU_GROUPS)
    ODBG(OLDT_Init)
        << "RISC-V machine-wide properties accepted without hwprobe: "
        << llvm::join(cpugroups::MachineWideProperties, ", ");
#endif
    for (size_t I = 0; I < CPUGroups.size(); ++I) {
      const CPUGroup &G = CPUGroups[I];
      std::string CPUs, Admitted;
      for (size_t C = 0; C < G.CPUs.size(); ++C) {
        (CPUs.empty() ? CPUs : CPUs += ",") += std::to_string(G.CPUs[C]);
        if (G.Admitted[C])
          (Admitted.empty() ? Admitted : Admitted += ",") +=
              std::to_string(G.CPUs[C]);
      }
      ODBG(OLDT_Init) << "CPU group '" << G.Name << "': plugin device " << I
                      << ", CPUs " << CPUs << ", admitted by platform "
                      << cpugroups::platformName() << ": "
                      << (Admitted.empty() ? "none" : Admitted);
#if defined(__riscv) && defined(OMPTARGET_HOST_CPU_GROUPS)
      ODBG(OLDT_Init) << "CPU group '" << G.Name << "': IMA_EXT_0 "
                      << llvm::format_hex(GroupISA[I].ImaExt0, 18) << ", VLEN "
                      << (GroupISA[I].VLen ? std::to_string(*GroupISA[I].VLen)
                                           : std::string("unknown"))
                      << ", from the platform: "
                      << (GroupISA[I].PlatformExtensions.empty()
                              ? "none"
                              : llvm::join(GroupISA[I].PlatformExtensions, ","))
                      << "; start-up CPUs IMA_EXT_0 "
                      << llvm::format_hex(HostISA.ImaExt0, 18) << ", VLEN "
                      << (HostISA.VLen ? std::to_string(*HostISA.VLen)
                                       : std::string("unknown"));
#endif
    }
    // After fork() group devices refuse in the child until it calls exec;
    // the handler only sets a flag, so it touches no lock.
    static const int AtFork =
        pthread_atfork(nullptr, nullptr, [] { GroupRoot::enterForkChild(); });
    if (AtFork)
      return Plugin::error(ErrorCode::BACKEND_FAILURE, "pthread_atfork: %s",
                           strerror(AtFork));
    return Plugin::success();
#endif
  }

#ifdef OMPTARGET_HOST_CPU_GROUPS
  /// Groups need the libomp that compiled code calls to be the one that holds
  /// the domain table, in one shared object that is not the program: a second
  /// copy of the runtime would run the regions outside the domains.
  static bool usesOneSharedRuntime(const kmp_cpu_domain_interface_t &Table) {
    auto MapOf = [](const void *Addr) -> const void * {
      // Only the identity of each link map is compared, so <link.h> (whose
      // ELF macros clash with LLVM's) is not needed.
      Dl_info Info;
      void *Map = nullptr;
      if (!Addr || !dladdr1(Addr, &Info, &Map, RTLD_DL_LINKMAP))
        return nullptr;
      return Map;
    };
    const void *Runtime = MapOf(&Table);
    if (!Runtime || MapOf(Table.fork_call) != Runtime)
      return false;
    for (const char *Name :
         {"__kmpc_fork_call", "__kmpc_global_thread_num", "__kmpc_barrier",
          "__kmpc_for_static_init_4", "__kmpc_omp_task_alloc",
          "omp_get_thread_num", "omp_get_num_threads"})
      if (MapOf(dlsym(RTLD_DEFAULT, Name)) != Runtime)
        return false;
    void *Program = dlopen(nullptr, RTLD_NOW);
    void *ProgramMap = nullptr;
    // A private static libomp can hide its fork routine from the dynamic
    // loader. Its weak device inquiry shims may still be exported to
    // resolve references from libomptarget, even after stripping.
    const void *Lookup = MapOf(dlsym(RTLD_DEFAULT, "omp_get_device_from_uid"));
    bool Valid = Program && Lookup &&
                 dlinfo(Program, RTLD_DI_LINKMAP, &ProgramMap) == 0 &&
                 ProgramMap != Runtime && ProgramMap != Lookup;
    if (Program)
      dlclose(Program);
    return Valid;
  }

#endif

  /// Whether LIBOMPTARGET_HOST_CPU_GROUPS was set; if so every device of
  /// this plugin is a CPU group, and CPUGroups[I] belongs to device I.
  bool GroupsRequested = false;
  std::vector<CPUGroup> CPUGroups;
#if defined(__riscv) && defined(OMPTARGET_HOST_CPU_GROUPS)
  /// What the start-up CPUs, and each group's CPUs, have in common.
  cpugroups::RISCVCPUSetISA HostISA;
  std::vector<cpugroups::RISCVCPUSetISA> GroupISA;
  /// This process's float ABI, which every image must share.
  static constexpr unsigned HostFloatABI =
#if defined(__riscv_float_abi_double)
      ELF::EF_RISCV_FLOAT_ABI_DOUBLE;
#elif defined(__riscv_float_abi_single)
      ELF::EF_RISCV_FLOAT_ABI_SINGLE;
#else
      ELF::EF_RISCV_FLOAT_ABI_SOFT;
#endif
#endif
};

#ifdef OMPTARGET_HOST_CPU_GROUPS
cpugroups::RootOps GenELF64DeviceTy::rootOps() const {
  const kmp_cpu_domain_interface_t &T = *getCPUDomainInterface();
  cpugroups::RootOps Ops;
  Ops.Prepare = [&T] { return T.prepare(); };
  Ops.Enter = [&T](int Num, const int *CPUs, int N, const unsigned char *A) {
    return T.enter(Num, CPUs, N, A);
  };
  Ops.Run = [&T](void (*Fn)(void *), void *Arg) { return T.run(Fn, Arg); };
  Ops.ThreadDeviceNum = [&T] { return T.thread_device_num(); };
  Ops.WaitTimeUs = [&T] { return T.wait_time_us(); };
  Ops.StackSize = [&T] { return T.stack_size(); };
  // libomptarget owns device numbers. The plugin is also linked into
  // libraries without these entry points, so they are found at run time;
  // group init already checked that the lookup resolves.
  using FromUidTy = int (*)(const char *);
  using ToUidTy = const char *(*)(int);
  using CountTy = int (*)();
  if (auto F = reinterpret_cast<FromUidTy>(
          dlsym(RTLD_DEFAULT, "omp_get_device_from_uid")))
    Ops.DeviceFromUid = F;
  if (auto F = reinterpret_cast<ToUidTy>(
          dlsym(RTLD_DEFAULT, "omp_get_uid_from_device")))
    Ops.UidFromDevice = F;
  if (auto F =
          reinterpret_cast<CountTy>(dlsym(RTLD_DEFAULT, "omp_get_num_devices")))
    Ops.NumDevices = F;
  if (auto F = reinterpret_cast<CountTy>(
          dlsym(RTLD_DEFAULT, "omp_get_initial_device")))
    Ops.InitialDevice = F;
  Ops.Debug = [](const std::string &Msg) { ODBG(OLDT_Init) << Msg; };
  const CPUGroup &G = *Group;
  Ops.PrepareRootThread = [&G]() -> std::string {
    if (auto Err = cpugroups::platformPrepareRootThread(G))
      return "CPU group '" + G.Name + "': " + toString(std::move(Err));
    return "";
  };
#if defined(__riscv) && defined(OMPTARGET_HOST_CPU_GROUPS)
  // A platform that knows the group's vector length is checked against the
  // root, once it runs on the group's CPUs, before any region.
  auto CheckVLen = [&G]() -> std::string {
    std::optional<unsigned> Expected = cpugroups::platformVectorBits(G);
    if (!Expected)
      return "";
    unsigned Bits = cpugroups::riscvCurrentVLen();
    if (!Bits)
      return "CPU group '" + G.Name + "': vector state disabled on root";
    if (Bits == *Expected)
      return "";
    return "CPU group '" + G.Name + "': measured VLEN " + std::to_string(Bits) +
           ", expected " + std::to_string(*Expected);
  };
#else
  auto CheckVLen = [] { return std::string(); };
#endif
  Ops.CheckRootThread = [&T, &G, Mem = LocalMem.get(), CheckVLen] {
    std::string Msg = CheckVLen();
    if (Msg.empty() && !Mem->publish(T.thread_device_num()))
      ODBG(OLDT_Init) << "CPU group '" << G.Name
                      << "': libomp does not take its core-local memory";
    return Msg;
  };
  return Ops;
}

Error GenELF64KernelTy::launchOn(GenericDeviceTy &GenericDevice,
                                 KernelLaunchArgsTy &Launch,
                                 AsyncInfoWrapperTy &Async) const {
  void **Args = Launch.Args;
  // In a fork child even the lease lock may be held by a thread that does not
  // exist there.
  if (GroupRoot::inForkChild())
    return Plugin::error(ErrorCode::UNSUPPORTED,
                         "CPU-group devices are not available in a child "
                         "process before exec");
  GroupRoot *Root = static_cast<GenELF64DeviceTy &>(GenericDevice).getRoot();
  if (!Root)
    return launchHost(Args);
  bool CanCopy = !Launch.NumArgs || Launch.ArgSizes;
  for (unsigned I = 0; CanCopy && I < Launch.NumArgs; ++I)
    CanCopy = Launch.ArgSizes[I] == sizeof(void *);
  if (Async.hasQueue() && CanCopy) {
    // The OpenMP host launch ABI supplies one pointer-sized slot per value.
    // Copy the values: the caller's array is gone once this returns. Up to two
    // fit into the job itself.
    auto &Device = static_cast<GenELF64DeviceTy &>(GenericDevice);
    const size_t N = Launch.NumArgs;
    if (N <= 2) {
      std::array<void *, 2> Values = {};
      for (uint32_t I = 0; I < N; ++I)
        std::memcpy(&Values[I], Args[I], sizeof(void *));
      return Device.submit(
          Async,
          [Kernel = Func, Values]() mutable {
            void *Slots[] = {&Values[0], &Values[1]};
            Kernel(Slots);
          },
          KernelImage);
    }
    // One allocation for the array of argument addresses and the values.
    auto Slots = std::make_unique<void *[]>(2 * N);
    for (uint32_t I = 0; I < N; ++I) {
      Slots[I] = &Slots[N + I];
      std::memcpy(Slots[I], Args[I], sizeof(void *));
    }
    return Device.submit(
        Async,
        [Kernel = Func, Slots = std::move(Slots)] { Kernel(Slots.get()); },
        KernelImage);
  }
  // Other liboffload clients may pass arbitrary argument storage.
  // Complete earlier copies and consume those arguments before returning.
  if (Async.hasQueue())
    if (auto Err = GenericDevice.synchronize(Async, false))
      return Err;
  std::string Msg = Root->launch(Func, Args, KernelImage);
  if (!Msg.empty())
    return Plugin::error(ErrorCode::BACKEND_FAILURE, "%s", Msg.c_str());
  return Plugin::success();
}

Error GenELF64DeviceTy::checkImageBeforeLoad(StringRef Image) {
  if (GroupRoot::inForkChild())
    return Plugin::error(
        ErrorCode::UNSUPPORTED,
        "CPU-group devices are not available in a child process before exec");
  if (!Group)
    return Plugin::success();
  switch (identify_magic(Image)) {
  case file_magic::elf:
  case file_magic::elf_relocatable:
  case file_magic::elf_executable:
  case file_magic::elf_shared_object:
    break;
  default:
    return Plugin::error(ErrorCode::INVALID_BINARY,
                         "CPU group '%s' accepts only ELF images",
                         Group->Name.c_str());
  }
  std::string Msg =
      static_cast<const GenELF64PluginTy &>(Plugin).groupImageRefusal(
          getDeviceId(), Image);
  if (!Msg.empty())
    return Plugin::error(ErrorCode::INVALID_BINARY, "%s", Msg.c_str());
  return Plugin::success();
}

#else
Error GenELF64KernelTy::launchOn(GenericDeviceTy &, KernelLaunchArgsTy &Args,
                                 AsyncInfoWrapperTy &) const {
  return launchHost(Args.Args);
}
#endif

template <typename... ArgsTy>
[[maybe_unused]] static Error Plugin::check(int32_t Code, const char *ErrMsg,
                                            ArgsTy... Args) {
  if (Code == 0)
    return Plugin::success();

  return Plugin::error(ErrorCode::UNKNOWN, ErrMsg, Args...,
                       std::to_string(Code).data());
}

} // namespace plugin
} // namespace offload
} // namespace llvm

extern "C" {
llvm::offload::plugin::GenericPluginTy *createPlugin_host() {
  return new llvm::offload::plugin::GenELF64PluginTy();
}
}

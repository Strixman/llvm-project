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

#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <pthread.h>
#include <string>
#include <unordered_map>
#include <vector>

#include "Shared/CPUDomain.h"
#include "Shared/Debug.h"
#include "Utils/ELF.h"

#include "CPUGroupISA.h"
#include "CPUGroupPlatform.h"
#include "CPUGroupRoot.h"
#include "CPUGroups.h"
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
using llvm::offload::plugin::cpugroups::GroupRoot;

namespace llvm {
namespace offload {
namespace plugin {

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

  /// Getter and setter for the handle of the loaded image.
  void *getHandle() const { return Handle; }
  void setHandle(void *H) { Handle = H; }

  uint64_t Serial = 0;

private:
  /// The image's handle from dlopen. The plugin owns it, so the image stays
  /// mapped until unloadBinaryImpl: a handle kept in a process-wide set would
  /// be closed by an exit handler that runs before the offload runtime's
  /// own teardown, while a region may still execute the image's code.
  void *Handle = nullptr;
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
    KernelImage = static_cast<GenELF64DeviceImageTy &>(Image).Serial;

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
    // TODO: The data will need to be copied locally if we ever support
    //       asynchronous kernel launches in the host interface.
    return launchOn(GenericDevice, LaunchArgs.Args);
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
  Error launchOn(GenericDeviceTy &GenericDevice, void **Args) const;

  /// Host kernel arguments are defined as an array of pointers, one per
  /// argument, each pointing to that argument's storage.
  using KernelTy = void(void **);
  /// The kernel function to execute.
  KernelTy *Func;
  /// The image that holds Func.
  uint64_t KernelImage = 0;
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
    if (Group) {
      setDeviceUidFromVendorUid("cpugroup-" + Group->Name);
      Root = std::make_unique<GroupRoot>(*Group, getDeviceUid(), rootOps());
    }
    return Plugin::success();
  }

  /// The root of this device's CPU group, or null for a stock host device.
  GroupRoot *getRoot() const { return Root.get(); }

  /// CPU-group devices run only ELF images, and only images their CPUs and
  /// the CPUs that load them can run: a bitcode image would be compiled and
  /// loaded without any check of the group's CPUs.
  Error checkImageBeforeLoad(StringRef Image) override;

  /// Unload the binary image.
  Error unloadBinaryImpl(DeviceImageTy *Image) override {
    if (GroupRoot::inForkChild())
      return Plugin::error(
          ErrorCode::UNSUPPORTED,
          "CPU-group devices are not available in a child process before exec");
    auto Elf = static_cast<GenELF64DeviceImageTy *>(Image);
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
    int Rc = Elf->getHandle() ? dlclose(Elf->getHandle()) : 0;
    const char *Msg = Rc ? dlerror() : nullptr;
    Plugin.free(Elf);
    if (Rc)
      return Plugin::error(ErrorCode::BACKEND_FAILURE,
                           "failed to unload target image: %s",
                           Msg ? Msg : "unknown error");
    return Plugin::success();
  }

  /// Deinitialize the device: stop its group's root, if any. From a thread
  /// of a group the root is left running, never joined.
  Error deinitImpl() override {
    if (Root && !Root->stop())
      (void)Root.release();
    Root.reset();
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

    SmallString<128> TmpFileName;
    int TmpFileFd;
    if (auto EC = llvm::sys::fs::createTemporaryFile("tmpfile", "tmp",
                                                     TmpFileFd, TmpFileName))
      return Plugin::error(
          ErrorCode::HOST_IO,
          "failed to create tmpfile for loading target image: %s",
          EC.message().c_str());

    // Write the image into the temporary file.
    llvm::raw_fd_ostream TmpFile(TmpFileFd, /*shouldClose=*/true);
    TmpFile.write(static_cast<const char *>(Image->getStart()),
                  Image->getSize());
    TmpFile.close();

    if (TmpFile.has_error())
      return Plugin::error(ErrorCode::HOST_IO,
                           "failed to write target image to tmpfile %s",
                           TmpFileName.c_str());

    // Load the temporary file as a dynamic library, with the flags
    // llvm::sys::DynamicLibrary uses.
    void *Handle = dlopen(TmpFileName.c_str(), RTLD_LAZY | RTLD_GLOBAL);
    if (!Handle) {
      const char *Msg = dlerror();
      return Plugin::error(ErrorCode::INVALID_BINARY,
                           "failed to load target image: %s",
                           Msg ? Msg : "unknown error");
    }
    if (Root) {
      Image->Serial = Root->registerImage();
      if (!Image->Serial) {
        dlclose(Handle);
        Plugin.free(Image);
        return Plugin::error(ErrorCode::BACKEND_FAILURE,
                             "cannot register CPU group image");
      }
    }
    Image->setHandle(Handle);

    return Image;
  }

  /// Allocate memory. Use std::malloc in all cases.
  Expected<void *> allocate(size_t Size, ol_alloc_type_t Kind,
                            size_t /* Alignment */) override {
    if (Size == 0)
      return nullptr;

    void *MemAlloc = nullptr;
    switch (Kind) {
    case OL_ALLOC_TYPE_DEVICE:
    case OL_ALLOC_TYPE_HOST:
    case OL_ALLOC_TYPE_MANAGED:
      MemAlloc = std::malloc(Size);
      break;
    default:
      llvm_unreachable("unexpected allocation type");
    }
    return MemAlloc;
  }

  /// Free the memory. Use std::free in all cases.
  Error free(void *TgtPtr, ol_alloc_type_t Kind) override {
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

  /// Submit data to the device (host to device transfer).
  Error dataSubmitImpl(void *TgtPtr, const void *HstPtr, int64_t Size,
                       AsyncInfoWrapperTy &AsyncInfoWrapper,
                       GenericProfilerTy *ProfilerPtr) override {
    std::memcpy(TgtPtr, HstPtr, Size);
    return Plugin::success();
  }

  /// Retrieve data from the device (device to host transfer).
  Error dataRetrieveImpl(void *HstPtr, const void *TgtPtr, int64_t Size,
                         AsyncInfoWrapperTy &AsyncInfoWrapper,
                         GenericProfilerTy *ProfilerPtr) override {
    std::memcpy(HstPtr, TgtPtr, Size);
    return Plugin::success();
  }

  Error dataMemcpyImpl(void *DstPtr, const void *SrcPtr, int64_t Size,
                       AsyncInfoWrapperTy &AsyncInfoWrapper) override {
    std::memcpy(DstPtr, SrcPtr, Size);
    return Plugin::success();
  }

  /// Exchange data between two devices within the plugin. This function is not
  /// supported in this plugin.
  Error dataExchangeImpl(const void *SrcPtr, GenericDeviceTy &DstGenericDevice,
                         void *DstPtr, int64_t Size,
                         AsyncInfoWrapperTy &AsyncInfoWrapper,
                         GenericProfilerTy *ProfilerPtr) override {
    std::memcpy(DstPtr, SrcPtr, Size);
    return Plugin::success();
  }

  Error dataFillImpl(void *TgtPtr, const void *PatternPtr, int64_t PatternSize,
                     int64_t Size,
                     AsyncInfoWrapperTy &AsyncInfoWrapper) override {
    if (PatternSize == 1) {
      std::memset(TgtPtr, *static_cast<const char *>(PatternPtr), Size);
    } else {
      for (unsigned int Step = 0; Step < Size; Step += PatternSize) {
        auto *Dst = static_cast<char *>(TgtPtr) + Step;
        std::memcpy(Dst, PatternPtr, PatternSize);
      }
    }

    return Plugin::success();
  }

  /// All functions are already synchronous. No need to do anything on this
  /// synchronization function.
  Error synchronizeImpl(__tgt_async_info &AsyncInfo,
                        bool ReleaseQueue) override {
    return Plugin::success();
  }

  /// All functions are already synchronous. No need to do anything on this
  /// query function.
  Error queryAsyncImpl(__tgt_async_info &AsyncInfo, bool ReleaseQueue,
                       bool *IsQueueWorkCompleted) override {
    if (IsQueueWorkCompleted)
      *IsQueueWorkCompleted = true;
    return Plugin::success();
  }

  Error enqueueHostCallImpl(void (*Callback)(void *), void *UserData,
                            AsyncInfoWrapperTy &AsyncInfo) override {
    Callback(UserData);
    return Plugin::success();
  };

  /// This plugin does not support the event API. Do nothing without failing.
  Error createEventImpl(void **EventPtrStorage, bool EnableProfiling) override {
    *EventPtrStorage = nullptr;
    return Plugin::success();
  }
  Error destroyEventImpl(void *EventPtr, bool EnableProfiling) override {
    return Plugin::success();
  }
  Error recordEventImpl(void *EventPtr, AsyncInfoWrapperTy &AsyncInfoWrapper,
                        bool EnableProfiling) override {
    return Plugin::success();
  }
  Error waitEventImpl(void *EventPtr,
                      AsyncInfoWrapperTy &AsyncInfoWrapper) override {
    return Plugin::success();
  }
  /// All operations are synchronous, so there is never pending work.
  Expected<bool> hasPendingWorkImpl(AsyncInfoWrapperTy &AsyncInfo) override {
    return false;
  }
  Expected<bool> isEventCompleteImpl(void *Event,
                                     AsyncInfoWrapperTy &AsyncInfo) override {
    return true;
  }
  Error syncEventImpl(void *EventPtr) override { return Plugin::success(); }
  Expected<float> getEventElapsedTimeImpl(void *StartEventPtr,
                                          void *EndEventPtr) override {
    return 0.0f;
  }

  /// Print information about the device.
  Expected<InfoTreeNode> obtainInfoImpl() override {
    constexpr auto uint32_max = std::numeric_limits<uint32_t>::max();
    InfoTreeNode Info;
    Info.add("Device Type", "Generic-elf-64bit");
    Info.add("Product Name", "Host", "", DeviceInfo::PRODUCT_NAME);
    Info.add("Vendor", "Unknown", "", DeviceInfo::VENDOR);
    Info.add("Vendor ID", 1, "", DeviceInfo::VENDOR_ID);
    Info.add("Device Name", "Host Offload Device", "", DeviceInfo::NAME);
    Info.add("Driver Version", "Unknown", "", DeviceInfo::DRIVER_VERSION);
    Info.add("Number of total EUs", 1, "", DeviceInfo::NUM_COMPUTE_UNITS);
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
  cpugroups::RootOps rootOps() const;

  /// The CPU group this device runs on, or null for a stock host device.
  const CPUGroup *Group;
  std::unique_ptr<GroupRoot> Root;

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
    void *Addr = dlsym(GenELF64Image.getHandle(), GlobalName);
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

  Error initAsyncInfoImpl(GenericDeviceTy &, AsyncInfoWrapperTy &) override {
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
#if defined(__riscv) && defined(__linux__)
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
#ifndef __linux__
    return Plugin::error(ErrorCode::UNSUPPORTED,
                         "%s: CPU groups are supported on Linux only",
                         cpugroups::GroupsEnvVar);
#else
    const kmp_cpu_domain_interface_t *Table = getCPUDomainInterface();
    if (!Table || !usesOneSharedRuntime(*Table) || programDefinesRuntime())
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
#if defined(__riscv) && defined(__linux__)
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
#if defined(__riscv) && defined(__linux__)
      ODBG(OLDT_Init) << "CPU group '" << G.Name << "': IMA_EXT_0 "
                      << llvm::format_hex(GroupISA[I].ImaExt0, 18) << ", VLEN "
                      << (GroupISA[I].VLen ? std::to_string(*GroupISA[I].VLen)
                                           : std::string("unknown"))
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

#ifdef __linux__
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

  /// Also check the regular symbol table for a local copy of libomp
  /// whose public entry points did not enter the dynamic symbol table.
  static bool programDefinesRuntime() {
    auto BufOrErr = MemoryBuffer::getFile("/proc/self/exe", /*IsText=*/false,
                                          /*RequiresNullTerminator=*/false);
    if (!BufOrErr)
      return false;
    auto ObjOrErr =
        object::ObjectFile::createObjectFile((*BufOrErr)->getMemBufferRef());
    if (!ObjOrErr) {
      consumeError(ObjOrErr.takeError());
      return false;
    }
    for (const object::SymbolRef &Sym : (*ObjOrErr)->symbols()) {
      Expected<StringRef> Name = Sym.getName();
      if (!Name) {
        consumeError(Name.takeError());
        continue;
      }
      if (*Name != "__kmpc_fork_call")
        continue;
      Expected<uint32_t> Flags = Sym.getFlags();
      if (!Flags) {
        consumeError(Flags.takeError());
        continue;
      }
      if (!(*Flags & object::SymbolRef::SF_Undefined))
        return true;
    }
    return false;
  }
#endif

  /// Whether LIBOMPTARGET_HOST_CPU_GROUPS was set; if so every device of
  /// this plugin is a CPU group, and CPUGroups[I] belongs to device I.
  bool GroupsRequested = false;
  std::vector<CPUGroup> CPUGroups;
#if defined(__riscv) && defined(__linux__)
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
#if defined(__riscv) && defined(__linux__)
  // A platform that knows the group's vector length is checked against the
  // root, once it runs on the group's CPUs, before any region.
  Ops.CheckRootThread = [&G]() -> std::string {
    std::optional<unsigned> Expected = cpugroups::platformVectorBits(G);
    if (!Expected)
      return "";
    unsigned long VLenB;
    asm volatile("csrr %0, 0xc22" : "=r"(VLenB));
    if (VLenB * 8 == *Expected)
      return "";
    return "CPU group '" + G.Name + "': measured VLEN " +
           std::to_string(VLenB * 8) + ", expected " +
           std::to_string(*Expected);
  };
#endif
  return Ops;
}

Error GenELF64KernelTy::launchOn(GenericDeviceTy &GenericDevice,
                                 void **Args) const {
  // In a fork child even the lease lock may be held by a thread that does not
  // exist there.
  if (GroupRoot::inForkChild())
    return Plugin::error(ErrorCode::UNSUPPORTED,
                         "CPU-group devices are not available in a child "
                         "process before exec");
  GroupRoot *Root = static_cast<GenELF64DeviceTy &>(GenericDevice).getRoot();
  if (!Root) {
    Func(Args);
    return Plugin::success();
  }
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

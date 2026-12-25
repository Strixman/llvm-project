set(machine ${CMAKE_SYSTEM_PROCESSOR})
if(CMAKE_SYSTEM_PROCESSOR MATCHES "ppc64le$")
  set(machine ppc64)
endif()

# Create the library and add the default arguments.
add_target_library(LLVMOffloadPlugin.host ${machine})

# Downstream: on riscv64 the SpacemiT K3 platform replaces the generic one.
# A group root runs the module, the root routine and the plugin code that
# calls it on its creator's X100 CPU before it unlocks itself onto A100 CPUs,
# so these files must contain no vector instruction.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64$")
  set(cpu_group_platform src/CPUGroupPlatformSpacemitK3.cpp
                         src/CPUGroupSpacemitK3DMA.cpp)
  set_source_files_properties(${cpu_group_platform}
                              src/CPUGroupRoot.cpp
                              src/CPUGroupLocalMemory.cpp
                              src/rtl.cpp
                              PROPERTIES COMPILE_OPTIONS "-march=rv64gc")
else()
  set(cpu_group_platform src/CPUGroupPlatformDefault.cpp)
endif()

target_sources(LLVMOffloadPlugin.host PRIVATE src/rtl.cpp)
if(OMPTARGET_HOST_CPU_GROUPS)
  target_compile_definitions(LLVMOffloadPlugin.host PRIVATE OMPTARGET_HOST_CPU_GROUPS)
  target_sources(LLVMOffloadPlugin.host PRIVATE
    src/CPUGroups.cpp
    src/CPUGroupISA.cpp
    src/CPUGroupRoot.cpp
    src/CPUGroupLocalMemory.cpp
    ${cpu_group_platform})
endif()


target_include_directories(LLVMOffloadPlugin.host PRIVATE
                           ${LIBOMPTARGET_INCLUDE_DIR})

# Define the target specific triples and ELF machine values.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "ppc64le$")
  list(APPEND LIBOMPTARGET_SYSTEM_TARGETS
       "powerpc64le-ibm-linux-gnu")
  set(LIBOMPTARGET_SYSTEM_TARGETS "${LIBOMPTARGET_SYSTEM_TARGETS}" PARENT_SCOPE)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "ppc64$")
  list(APPEND LIBOMPTARGET_SYSTEM_TARGETS
       "powerpc64-ibm-linux-gnu")
  set(LIBOMPTARGET_SYSTEM_TARGETS "${LIBOMPTARGET_SYSTEM_TARGETS}" PARENT_SCOPE)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64$")
  list(APPEND LIBOMPTARGET_SYSTEM_TARGETS
       "x86_64-unknown-linux-gnu")
  set(LIBOMPTARGET_SYSTEM_TARGETS "${LIBOMPTARGET_SYSTEM_TARGETS}" PARENT_SCOPE)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64$")
  list(APPEND LIBOMPTARGET_SYSTEM_TARGETS
       "aarch64-unknown-linux-gnu")
  set(LIBOMPTARGET_SYSTEM_TARGETS "${LIBOMPTARGET_SYSTEM_TARGETS}" PARENT_SCOPE)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "s390x$")
  list(APPEND LIBOMPTARGET_SYSTEM_TARGETS
       "s390x-ibm-linux-gnu")
  set(LIBOMPTARGET_SYSTEM_TARGETS "${LIBOMPTARGET_SYSTEM_TARGETS}" PARENT_SCOPE)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64$")
  list(APPEND LIBOMPTARGET_SYSTEM_TARGETS
       "riscv64-unknown-linux-gnu")
  set(LIBOMPTARGET_SYSTEM_TARGETS "${LIBOMPTARGET_SYSTEM_TARGETS}" PARENT_SCOPE)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "loongarch64$")
  list(APPEND LIBOMPTARGET_SYSTEM_TARGETS
       "loongarch64-unknown-linux-gnu")
  set(LIBOMPTARGET_SYSTEM_TARGETS "${LIBOMPTARGET_SYSTEM_TARGETS}" PARENT_SCOPE)
endif()

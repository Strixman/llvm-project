set(host_src ${CMAKE_CURRENT_SOURCE_DIR}/../../liboffload/plugins/host/src)

add_unittest(OffloadUnitTests HostCPUGroups.unittests
  CPUGroupsTest.cpp
  CPUGroupISATest.cpp
  LocalMemoryTest.cpp
  RootQueueTest.cpp
  ${host_src}/CPUGroups.cpp
  ${host_src}/CPUGroupISA.cpp
  ${host_src}/CPUGroupLocalMemory.cpp
  ${host_src}/CPUGroupRoot.cpp)
target_include_directories(HostCPUGroups.unittests PRIVATE ${host_src} ${LIBOMPTARGET_INCLUDE_DIR})
if(LLVM_LINK_LLVM_DYLIB)
  target_link_libraries(HostCPUGroups.unittests PRIVATE LLVM)
else()
  llvm_map_components_to_libnames(host_cpu_groups_llvm_libs Support Object
                                  TargetParser)
  target_link_libraries(HostCPUGroups.unittests PRIVATE
                        ${host_cpu_groups_llvm_libs})
endif()
target_link_libraries(HostCPUGroups.unittests PRIVATE ${OFFLOAD_PTHREAD_LIB})

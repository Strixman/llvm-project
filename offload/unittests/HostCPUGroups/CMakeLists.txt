set(host_src ${CMAKE_CURRENT_SOURCE_DIR}/../../liboffload/plugins/host/src)

add_unittest(OffloadUnitTests HostCPUGroups.unittests
  CPUGroupsTest.cpp
  ${host_src}/CPUGroups.cpp)
target_include_directories(HostCPUGroups.unittests PRIVATE ${host_src})
if(LLVM_LINK_LLVM_DYLIB)
  target_link_libraries(HostCPUGroups.unittests PRIVATE LLVM)
else()
  llvm_map_components_to_libnames(host_cpu_groups_llvm_libs Support)
  target_link_libraries(HostCPUGroups.unittests PRIVATE
                        ${host_cpu_groups_llvm_libs})
endif()

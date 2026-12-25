// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: env -u LIBOMPTARGET_HOST_CPU_GROUPS %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic
// RUN: env LIBOMPTARGET_HOST_CPU_GROUPS= %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic

// Without the variable, or with it empty, the host plugin keeps its four
// stock devices and their UIDs.

// CHECK-NOT: error
// CHECK: devices 4
// CHECK-NEXT: uid 0 [[PLUGIN:[a-z0-9_]+]]-0
// CHECK-NEXT: uid 1 [[PLUGIN]]-1
// CHECK-NEXT: uid 2 [[PLUGIN]]-2
// CHECK-NEXT: uid 3 [[PLUGIN]]-3
// CHECK-NEXT: offloaded 1

#include <omp.h>
#include <stdio.h>

int main(void) {
  int n = omp_get_num_devices();
  printf("devices %d\n", n);
  for (int i = 0; i < n; ++i)
    printf("uid %d %s\n", i, omp_get_uid_from_device(i));
  int on_host = 1;
#pragma omp target map(from : on_host)
  on_host = omp_is_initial_device();
  printf("offloaded %d\n", !on_host);
  return 0;
}

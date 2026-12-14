// clang-format off
// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: env LIBOMPTARGET_INFO=8 OMP_TARGET_OFFLOAD=DEFAULT %libomptarget-run-fail-generic kernel 2>&1 | %fcheck-generic
// RUN: env LIBOMPTARGET_INFO=8 OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-fail-generic kernel 2>&1 | %fcheck-generic
// RUN: env LIBOMPTARGET_INFO=8 OMP_TARGET_OFFLOAD=DEFAULT %libomptarget-run-fail-generic data 2>&1 | %fcheck-generic
// RUN: env LIBOMPTARGET_INFO=8 OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-fail-generic data 2>&1 | %fcheck-generic
// clang-format on

// A target construct reached from a group region through host code is refused
// before anything is mapped, and stops the program: the default policy is
// mandatory once devices exist.

// CHECK-NOT: Creating new map entry
// CHECK: target construct reached from inside a CPU-group device region
// CHECK-NOT: nested construct ran
// CHECK-NOT: mapped
// CHECK-NOT: Creating new map entry

#include "groups.h"

static const char *mode;
static int x = 1;

static void nested(void) {
  if (!strcmp(mode, "kernel")) {
#pragma omp target map(tofrom : x)
    x = 2;
  } else {
#pragma omp target data map(tofrom : x)
    x = 3;
  }
  printf("nested construct ran\n");
}

int main(int argc, char **argv) {
  groups_setup(argv);
  mode = argc > 1 ? argv[1] : "kernel";
  void (*f)(void) = nested;
  int d = groups_device(0);
  // The construct would map x for the first time; any mapping before the
  // refusal would show as present.
#pragma omp target device(d) firstprivate(f)
  f();
  if (omp_target_is_present(&x, d))
    printf("mapped\n");
  return 0;
}

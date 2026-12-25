// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: env OMP_STACKSIZE=4M %libomptarget-run-generic | %fcheck-generic
// RUN: env OMP_STACKSIZE=16M %libomptarget-run-generic | %fcheck-generic

// The root's stack follows OMP_STACKSIZE: a region recurses through three
// quarters of it.

// CHECK: recursed

#include "groups.h"

static long depth(volatile char *prev, long left) {
  volatile char frame[1024];
  frame[0] = prev ? prev[0] : 1;
  return left <= 0 ? frame[0] : depth(frame, left - (long)sizeof(frame)) + 1;
}

int main(int argc, char **argv) {
  groups_setup(argv);
  long bytes = strtol(getenv("OMP_STACKSIZE"), NULL, 10) * 1024 * 1024 * 3 / 4;
  long frames = 0;
  int d = groups_device(0);
#pragma omp target device(d) map(from : frames) firstprivate(bytes)
  frames = depth(NULL, bytes);
  GROUPS_CHECK(frames > 0);
  printf("recursed\n");
  return 0;
}

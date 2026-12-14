// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic | %fcheck-generic
// RUN: env LIBOMP_USE_HIDDEN_HELPER_TASK=0 %libomptarget-run-generic \
// RUN:   | %fcheck-generic
// RUN: env LIBOMP_NUM_HIDDEN_HELPER_THREADS=1 %libomptarget-run-generic \
// RUN:   | %fcheck-generic

// target nowait with depend across both groups: a chain alternating between
// the groups keeps its order, and with more independent regions than helper
// threads every region still completes. The program waits for its tasks with
// taskwait, never relying on a barrier (stock L51).

// CHECK: chain 64
// CHECK: independent 32

#include "groups.h"

int main(int argc, char **argv) {
  groups_setup(argv);
  int d[2] = {groups_device(0), groups_device(groups_count - 1)};
  int value = 0;
  for (int i = 0; i < 64; ++i) {
    int dev = d[i % 2], expect = i;
#pragma omp target nowait device(dev) depend(inout : value)                    \
    map(tofrom : value) firstprivate(expect)
    {
      if (value == expect)
        ++value;
    }
  }
#pragma omp taskwait
  printf("chain %d\n", value);

  int done[32] = {0};
  for (int i = 0; i < 32; ++i) {
    int dev = d[i % 2];
#pragma omp target nowait device(dev) map(tofrom : done[i : 1])
    {
      int n = 0;
#pragma omp parallel reduction(+ : n)
      n += 1;
      done[i] = n > 0;
    }
  }
#pragma omp taskwait
  int sum = 0;
  for (int i = 0; i < 32; ++i)
    sum += done[i];
  printf("independent %d\n", sum);
  return 0;
}

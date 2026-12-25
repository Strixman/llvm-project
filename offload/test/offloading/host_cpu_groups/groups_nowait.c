// REQUIRES: host || riscv64-unknown-linux-gnu
// REQUIRES: host-at-least-2-cpus
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic | %fcheck-generic
// RUN: env LIBOMP_USE_HIDDEN_HELPER_TASK=0 %libomptarget-run-generic \
// RUN:   | %fcheck-generic
// RUN: env LIBOMP_NUM_HIDDEN_HELPER_THREADS=1 %libomptarget-run-generic \
// RUN:   | %fcheck-generic

// RUN: env LIBOMP_NUM_HIDDEN_HELPER_THREADS=1 OMPTARGET_QUERY_COUNT_MAX=1000000 %libomptarget-run-generic busy \
// RUN:   | %fcheck-generic --check-prefix=BUSY
// RUN: env LIBOMP_NUM_HIDDEN_HELPER_THREADS=2 %libomptarget-run-generic busy \
// RUN:   | %fcheck-generic --check-prefix=BUSY

// BUSY: both groups running
// BUSY: chain 64
// BUSY: independent 32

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
  int started = 0, release = 0;
  int *ready = &started, *go = &release;
  if (argc > 1) {
    // Both devices must make progress even with a single hidden helper.
    GROUPS_CHECK(d[0] != d[1]);
    for (int i = 0; i < 2; ++i) {
      int dev = d[i];
#pragma omp target nowait device(dev) firstprivate(ready, go)
      {
        __atomic_fetch_add(ready, 1, __ATOMIC_RELEASE);
        while (!__atomic_load_n(go, __ATOMIC_ACQUIRE))
          sched_yield();
      }
    }
    while (__atomic_load_n(ready, __ATOMIC_ACQUIRE) != 2)
      sched_yield();
    printf("both groups running\n");
  }
  for (int i = 0; i < 64; ++i) {
    int dev = d[i % 2], expect = i;
#pragma omp target nowait device(dev) depend(inout : value)                    \
    map(tofrom : value) firstprivate(expect)
    {
      if (value == expect)
        ++value;
    }
  }
  __atomic_store_n(go, 1, __ATOMIC_RELEASE);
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

// RUN: %libomptarget-compile-generic
// RUN: env OMP_CANCELLATION=true OMPTARGET_QUERY_COUNT_THRESHOLD=1000000 \
// RUN:   OMPTARGET_QUERY_COUNT_MAX=1000000 %libomptarget-run-generic \
// RUN:   | %fcheck-generic
// RUN: env OMP_CANCELLATION=true OMPTARGET_QUERY_COUNT_THRESHOLD=1000000 \
// RUN:   OMPTARGET_QUERY_COUNT_MAX=1000000 LIBOMP_USE_HIDDEN_HELPER_TASK=0 \
// RUN:   %libomptarget-run-generic | %fcheck-generic
// REQUIRES: host || riscv64-unknown-linux-gnu
// REQUIRES: host-at-least-2-cpus

// Cancelling a taskgroup does not discard a target task whose region already
// runs: the task still completes, and the end of the taskgroup waits for it.
// The high query limits keep the thread from waiting for the region instead.

#include "groups.h"

int main(int argc, char **argv) {
  (void)argc;
  groups_setup(argv);
  int dev = groups_device(0);
  int ran = 0, started = 0;
  int *flag = &started;
#pragma omp parallel num_threads(2)
#pragma omp single
#pragma omp taskgroup
  {
#pragma omp target nowait device(dev) map(tofrom : ran) firstprivate(flag)
    {
      __atomic_store_n(flag, 1, __ATOMIC_RELEASE);
      usleep(200000);
      ran = 1;
    }
    while (!__atomic_load_n(&started, __ATOMIC_ACQUIRE)) {
#pragma omp taskyield
    }
#pragma omp task
    {
#pragma omp cancel taskgroup
    }
  }
  GROUPS_CHECK(ran == 1);
  // CHECK: PASS
  printf("PASS\n");
}

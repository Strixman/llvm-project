// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-and-run-generic

// A target nowait region may still run when main returns. Its image must stay
// mapped until the region ends: the exit handler below runs before the offload
// runtime's own teardown and waits for the region, but the plugin used to
// register its image handles in a process-wide set whose exit handler closed
// them first.

#include <omp.h>
#include <sched.h>
#include <stdlib.h>

static int started, stopping;

static void drain(void) {
  __atomic_store_n(&stopping, 1, __ATOMIC_RELEASE);
#pragma omp taskwait
}

int main(void) {
  if (atexit(drain))
    return 1;
  int *s = &started, *t = &stopping;
#pragma omp target nowait firstprivate(s, t)
  {
    __atomic_store_n(s, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n(t, __ATOMIC_ACQUIRE))
      sched_yield();
  }
  while (!__atomic_load_n(&started, __ATOMIC_ACQUIRE))
    sched_yield();
  return 0;
}

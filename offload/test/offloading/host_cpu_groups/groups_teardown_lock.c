// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-and-run-generic

#include <omp.h>
#include <sched.h>
#include <stdlib.h>

// Keep the query in host code so it calls the same runtime as the launcher.
static int started, stopping, count;
static void query(void) {
  do {
    if (omp_get_num_devices() != count)
      abort();
    __atomic_store_n(&started, 1, __ATOMIC_RELEASE);
  } while (!__atomic_load_n(&stopping, __ATOMIC_ACQUIRE));
}

static void drain(void) {
  __atomic_store_n(&stopping, 1, __ATOMIC_RELEASE);
#pragma omp taskwait
}

int main(void) {
  count = omp_get_num_devices();
  if (count < 1 || atexit(drain))
    return 1;
  void (*body)(void) = query;
#pragma omp target nowait firstprivate(body)
  body();
  while (!__atomic_load_n(&started, __ATOMIC_ACQUIRE))
    sched_yield();
  return 0;
}

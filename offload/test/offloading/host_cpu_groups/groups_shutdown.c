// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic -ldl
// RUN: %libomptarget-run-generic
// RUN: env OMP_STACKSIZE=5632K %libomptarget-run-generic starting

// main returns while a region runs on each group: the shutdown waits for those
// regions, stops admission and joins each root, without a hang, and the
// process exits with main's status. Each region keeps querying the device
// count while the devices are being deinitialized (O29).
//
// Every launch has reached its root before main returns: libomptarget frees
// its tables at exit under any thread still entering a target construct,
// which crashes stock runtimes with ordinary host devices too (hazard O44).
// Draining accepted jobs and stopping while a root starts are forced in
// RootQueueTest.

#include "groups_starting.h"

static int started, during_start;

static void *launcher(void *arg) {
  long id = (long)arg;
  int d = groups_device((int)(id % groups_count)), bad = 0, *s = &started;
  hold_root = during_start;
#pragma omp target device(d) map(tofrom : bad) firstprivate(s)
  {
    __atomic_fetch_add(s, 1, __ATOMIC_RELEASE);
    double end = omp_get_wtime() + 0.3;
    while (omp_get_wtime() < end)
      bad += omp_get_num_devices() < 1;
  }
  GROUPS_CHECK(!bad);
  return NULL;
}

int main(int argc, char **argv) {
  groups_setup(argv);
  pthread_t t;
  if (argc > 1 && !strcmp(argv[1], "starting")) {
    // The first exit handler releases the creator. No launch can begin
    // after main returns.
    during_start = 1;
    GROUPS_CHECK(!atexit(resume_start));
    GROUPS_CHECK(!pthread_create(&t, NULL, launcher, NULL));
    GROUPS_CHECK(!pthread_detach(t));
    wait_for_start();
    return 0;
  }
  for (long i = 0; i < groups_count; ++i) {
    GROUPS_CHECK(!pthread_create(&t, NULL, launcher, (void *)i));
    GROUPS_CHECK(!pthread_detach(t));
  }
  while (__atomic_load_n(&started, __ATOMIC_ACQUIRE) < groups_count)
    sched_yield();
  return 0;
}

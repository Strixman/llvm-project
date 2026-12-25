// RUN: %libomp-cxx-compile && env KMP_BLOCKTIME=0 %libomp-run
// RUN: env KMP_BLOCKTIME=infinite %libomp-run
// RUN: %libomp-run main
// REQUIRES: linux

// A thread ends, or the program does, without waiting for a chain of tasks:
// hidden helper -> regular -> hidden helper. The regular task can only run on
// the thread that created it, so that thread must not just wait for the
// helpers.

#include "common.h"
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <unistd.h>

static int x, ran;

static kmp_int32 helper(kmp_int32, void *) {
  usleep(5000);
  __atomic_fetch_add(&ran, 1, __ATOMIC_RELAXED);
  return 0;
}

static kmp_int32 regular(kmp_int32, void *) {
  __atomic_fetch_add(&ran, 1, __ATOMIC_RELAXED);
  return 0;
}

static void *chain(void *) {
  kmp_int32 gtid = __kmpc_global_thread_num(nullptr);
  kmp_depend_info_t dep;
  dep.base_addr = reinterpret_cast<kmp_intptr_t>(&x);
  dep.len = sizeof(x);
  dep.flag = 3; // INOUT
  for (int i = 0; i < 3; ++i) {
    kmp_task_t *task =
        i == 1 ? __kmpc_omp_task_alloc(
                     nullptr, gtid, 1, sizeof(kmp_task_t), 0,
                     reinterpret_cast<kmp_routine_entry_t>(regular))
               : __kmpc_omp_target_task_alloc(
                     nullptr, gtid, 1, sizeof(kmp_task_t), 0,
                     reinterpret_cast<kmp_routine_entry_t>(helper), -1);
    __kmpc_omp_task_with_deps(nullptr, gtid, task, 1, &dep, 0, nullptr);
  }
  return nullptr;
}

int main(int argc, char **) {
  alarm(60); // A deadlock ends the test.
  if (argc > 1) {
    chain(nullptr);
    return 0;
  }
  for (int i = 1; i <= 20; ++i) {
    pthread_t t;
    if (pthread_create(&t, nullptr, chain, nullptr) || pthread_join(t, nullptr))
      return EXIT_FAILURE;
    if (ran != 3 * i) {
      fprintf(stderr, "error: %d of %d tasks ran\n", ran, 3 * i);
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

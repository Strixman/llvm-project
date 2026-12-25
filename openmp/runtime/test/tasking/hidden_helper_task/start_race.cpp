// RUN: %libomp-cxx-compile-and-run
// REQUIRES: linux

// The first hidden helper task starts the helper team. Threads that other roots
// create at that moment must not get the slots of the helpers: tasks would then
// be handed to a thread of an ordinary team.

#include "common.h"
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <sys/wait.h>
#include <unistd.h>

static int failed;

static void check(bool ok) {
  if (!ok)
    __atomic_store_n(&failed, 1, __ATOMIC_RELAXED);
}

static bool is_helper(kmp_int32 gtid) {
  return gtid >= 1 && gtid <= get_num_hidden_helper_threads();
}

static kmp_int32 body(kmp_int32 gtid, void *) {
  check(is_helper(gtid));
  return 0;
}

static void *region(void *arg) {
  usleep(*static_cast<int *>(arg));
  for (int i = 2; i < 8; ++i) {
#pragma omp parallel num_threads(i)
    check(!is_helper(__kmpc_global_thread_num(nullptr)));
  }
  return nullptr;
}

static int child(int delay) {
  pthread_t threads[4];
  for (pthread_t &t : threads)
    if (pthread_create(&t, nullptr, region, &delay))
      return EXIT_FAILURE;
  kmp_int32 gtid = __kmpc_global_thread_num(nullptr);
  for (int i = 0; i < 16; ++i) {
    kmp_task_t *task = __kmpc_omp_target_task_alloc(
        nullptr, gtid, 1, sizeof(kmp_task_t), 0,
        reinterpret_cast<kmp_routine_entry_t>(body), -1);
    __kmpc_omp_task(nullptr, gtid, task);
  }
  __kmpc_omp_taskwait(nullptr, gtid);
  for (pthread_t &t : threads)
    pthread_join(t, nullptr);
  return failed;
}

int main(int argc, char **argv) {
  if (argc > 1)
    return child(std::atoi(argv[1]));
  // The team starts once per process. Try different moments.
  for (int i = 0; i < 100; ++i) {
    char delay[16];
    snprintf(delay, sizeof(delay), "%d", i * 10);
    pid_t pid = fork();
    if (!pid) {
      execl("/proc/self/exe", argv[0], delay, (char *)nullptr);
      _exit(1);
    }
    int status;
    alarm(60); // A hang ends the test.
    if (pid < 0 || waitpid(pid, &status, 0) != pid || status) {
      fprintf(stderr, "error: process %d failed, status %d\n", i, status);
      return EXIT_FAILURE;
    }
  }
  return EXIT_SUCCESS;
}

// RUN: %libomp-compile-and-run
// RUN: %libomp-run hard
// REQUIRES: linux

// Hidden helper tasks keep working after another root thread exits, and
// after a hard pause.

#include <omp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*entry_t)(int, void *);
void *__kmpc_omp_target_task_alloc(void *, int, int, size_t, size_t, entry_t,
                                   int64_t);
int __kmpc_omp_task(void *, int, void *);
int __kmpc_omp_taskwait(void *, int);
int __kmpc_global_thread_num(void *);

static volatile int ran_on;

static int body(int gtid, void *task) {
  ran_on = gtid;
  return 0;
}

static int hidden_task(void) {
  int gtid = __kmpc_global_thread_num(NULL);
  void *t = __kmpc_omp_target_task_alloc(NULL, gtid, 1, 64, 0, body, -1);
  ran_on = -1;
  __kmpc_omp_task(NULL, gtid, t);
  __kmpc_omp_taskwait(NULL, gtid);
  return ran_on;
}

static void *sibling(void *arg) {
#pragma omp parallel num_threads(2)
  {
  }
  return arg;
}

int main(int argc, char **argv) {
  int failures = 0;
  if (hidden_task() <= 0)
    ++failures;
  for (int i = 0; i < 3; ++i) {
    pthread_t t;
    pthread_create(&t, 0, sibling, 0);
    pthread_join(t, 0);
    if (hidden_task() <= 0) {
      fprintf(stderr, "error: hidden task failed after a root exited\n");
      ++failures;
    }
  }
  if (argc > 1 && strcmp(argv[1], "hard") == 0) {
    omp_pause_resource_all(omp_pause_hard);
    if (hidden_task() < 0) {
      fprintf(stderr, "error: hidden task failed after a hard pause\n");
      ++failures;
    }
  }
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

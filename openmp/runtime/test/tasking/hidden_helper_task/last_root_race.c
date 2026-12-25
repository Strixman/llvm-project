// RUN: %libomp-compile-and-run
// REQUIRES: linux

// The main thread never uses OpenMP, so every root is a thread that exits.
// Two such threads overlap: one may exit as the last root, and stop the
// hidden helper team, while the other is just starting to use it. Every
// hidden helper task must still run, and nothing may hang.

#include <omp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef int (*entry_t)(int, void *);
void *__kmpc_omp_target_task_alloc(void *, int, int, size_t, size_t, entry_t,
                                   int64_t);
int __kmpc_omp_task(void *, int, void *);
int __kmpc_omp_taskwait(void *, int);
int __kmpc_global_thread_num(void *);

static volatile int ran_on[2];
static int body0(int gtid, void *task) {
  ran_on[0] = gtid;
  return 0;
}
static int body1(int gtid, void *task) {
  ran_on[1] = gtid;
  return 0;
}

static void *user(void *arg) {
  int k = (int)(intptr_t)arg;
  if (k) { // let the two threads overlap at varying points
    struct timespec ts = {0, (rand() % 200) * 1000};
    nanosleep(&ts, NULL);
  }
  int gtid = __kmpc_global_thread_num(NULL);
  void *t =
      __kmpc_omp_target_task_alloc(NULL, gtid, 1, 64, 0, k ? body1 : body0, -1);
  ran_on[k] = -1;
  __kmpc_omp_task(NULL, gtid, t);
  __kmpc_omp_taskwait(NULL, gtid);
  return NULL;
}

int main(void) {
  int failures = 0;
  for (int i = 0; i < 200; ++i) {
    pthread_t a, b;
    pthread_create(&a, NULL, user, (void *)0);
    pthread_create(&b, NULL, user, (void *)1);
    pthread_join(a, NULL);
    pthread_join(b, NULL);
    if (ran_on[0] < 0 || ran_on[1] < 0) {
      fprintf(stderr, "error: round %d: a hidden helper task did not run\n", i);
      ++failures;
    }
  }
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

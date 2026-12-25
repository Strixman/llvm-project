// RUN: %libomp-compile-and-run
// RUN: env OMP_WAIT_POLICY=passive %libomp-run
// REQUIRES: linux

// Root threads create tasks that the workers of their teams run and free,
// then exit. The workers go back to the thread pool and serve later roots.
// Memory a worker freed for an exited root must already be back with that
// root before it exits; nothing may touch the exited root's memory later.

#include <omp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

static void *user(void *arg) {
  int sum = 0;
#pragma omp parallel num_threads(4) reduction(+ : sum)
  {
#pragma omp single
    for (int i = 0; i < 200; ++i) {
#pragma omp task shared(sum) firstprivate(i)
      {
#pragma omp atomic
        sum += i % 3;
      }
    }
  }
  *(int *)arg = sum;
  return NULL;
}

int main(void) {
  int expect = 0;
  for (int i = 0; i < 200; ++i)
    expect += i % 3;
  for (int round = 0; round < 300; ++round) {
    pthread_t t;
    int got = -1;
    pthread_create(&t, NULL, user, &got);
    pthread_join(t, NULL);
    if (got != expect) {
      fprintf(stderr, "error: round %d: sum %d, expected %d\n", round, got,
              expect);
      return EXIT_FAILURE;
    }
  }
  printf("passed\n");
  return EXIT_SUCCESS;
}

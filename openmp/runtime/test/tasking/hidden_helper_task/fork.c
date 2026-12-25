// RUN: %libomp-compile && %libomp-run
// RUN: env LIBOMP_NUM_HIDDEN_HELPER_THREADS=1 %libomp-run
// REQUIRES: linux

// gcc/icc target offloading is incompatible with libomp
// UNSUPPORTED: icc, gcc

// A fork child has none of its parent's hidden helper threads. It must not
// wait for them at exit, and it starts its own when it needs them.

#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

__attribute__((noinline)) static int run_task(void) {
  int value = 0;
#pragma omp target nowait map(from : value)
  value = 1;
#pragma omp taskwait
  return value;
}

int main(void) {
  if (!run_task())
    return 1;
  for (int use = 0; use < 2; ++use) {
    pid_t pid = fork();
    if (pid == 0) {
      alarm(30); // the default action ends a child that hangs
      exit(use && !run_task());
    }
    int status;
    if (pid < 0 || waitpid(pid, &status, 0) != pid || status != 0) {
      printf("child %d failed\n", use);
      return 1;
    }
  }
  if (!run_task())
    return 1;
  puts("passed");
  return 0;
}

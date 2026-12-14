// RUN: %libomp-compile && env OMP_WAIT_POLICY=passive %libomp-run
// REQUIRES: linux
#include <omp.h>
#include <stdio.h>
__attribute__((noinline)) static int run_task(void) {
  int value = 0;
#pragma omp target nowait map(from : value)
  value = 1;
#pragma omp taskwait
  return value;
}
int main(void) {
  for (int i = 0; i < 50; i++) {
    if (run_task() != 1 || omp_pause_resource_all(omp_pause_hard))
      return 1;
  }
  puts("passed");
}

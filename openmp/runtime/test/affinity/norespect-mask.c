// RUN: %libomp-compile -D_GNU_SOURCE
// RUN: env KMP_AFFINITY=norespect,none %libomp-run
// RUN: env KMP_AFFINITY=norespect,compact %libomp-run
// REQUIRES: linux, affinity, multicpu

// Some kernels reject a mask containing even one inaccessible CPU. With
// norespect, the host must still initialize and use only bindable CPUs.
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
  int procs = omp_get_num_procs(), threads = 0, errors = 0;
#pragma omp parallel num_threads(2) reduction(+ : threads, errors)
  {
    cpu_set_t allowed;
    ++threads;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) ||
        !CPU_ISSET(sched_getcpu(), &allowed) || CPU_COUNT(&allowed) > procs)
      ++errors;
  }
  printf("threads %d processors %d errors %d\n", threads, procs, errors);
  return threads != 2 || errors || procs < 1;
}

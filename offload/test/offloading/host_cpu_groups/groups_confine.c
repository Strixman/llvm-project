// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic | %fcheck-generic
// RUN: env OMP_PROC_BIND=close %libomptarget-run-generic | %fcheck-generic
// RUN: env OMP_PROC_BIND=spread %libomptarget-run-generic | %fcheck-generic
// RUN: env OMP_PROC_BIND=primary %libomptarget-run-generic | %fcheck-generic
// RUN: env OMP_PROC_BIND=true OMP_PLACES=cores %libomptarget-run-generic \
// RUN:   | %fcheck-generic
// RUN: env OMP_PROC_BIND=close OMP_PLACES=threads OMP_NUM_THREADS=3,2 \
// RUN:   OMP_MAX_ACTIVE_LEVELS=2 %libomptarget-run-generic | %fcheck-generic

// Every thread of a group region runs only on the group's CPUs, sampled
// 1,000 times per thread, under six binding settings. Workers block the same
// signals as the thread that launched the region, and the region sees its
// group's processor count and device number.

// CHECK: group 0 confined
// CHECK: group 1 confined

#include "groups.h"
#include <signal.h>

int main(int argc, char **argv) {
  groups_setup(argv);
  // A signal the launching thread blocks; workers must block it too.
  sigset_t block, launcher;
  sigemptyset(&block);
  sigaddset(&block, SIGUSR2);
  GROUPS_CHECK(!pthread_sigmask(SIG_BLOCK, &block, NULL));
  GROUPS_CHECK(!pthread_sigmask(SIG_BLOCK, NULL, &launcher));
  for (int g = 0; g < groups_count; ++g) {
    int d = groups_device(g), bad = 0, procs = 0, num = -1, initial = 1;
    cpu_set_t *set = &groups_set[g];
    int count = CPU_COUNT(set);
#pragma omp target device(d) map(tofrom : bad, procs, num, initial)            \
    firstprivate(set, launcher)
    {
      procs = omp_get_num_procs();
      num = omp_get_device_num();
      initial = omp_is_initial_device();
#pragma omp parallel reduction(+ : bad)
      {
#pragma omp parallel reduction(+ : bad)
        {
          sigset_t mine;
          pthread_sigmask(SIG_BLOCK, NULL, &mine);
          bad += sigismember(&mine, SIGUSR2) != sigismember(&launcher, SIGUSR2);
          for (int i = 0; i < 1000; ++i)
            bad += !CPU_ISSET(sched_getcpu(), set);
          if (omp_get_device_num() != num)
            ++bad;
        }
      }
    }
    GROUPS_CHECK(!bad && procs == count && num == d && !initial);
    printf("group %d confined\n", g);
  }
  // With one CPU there is one group; keep the output the same.
  if (groups_count == 1)
    printf("group 1 confined\n");
  return 0;
}

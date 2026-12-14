// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic | %fcheck-generic
// RUN: env OMP_WAIT_POLICY=passive %libomptarget-run-generic | %fcheck-generic

// 1,000 launches from each of two threads, alternating between the groups,
// under both wait policies: every region runs on its group and computes the
// right sum.

// CHECK: soaked

#include "groups.h"
#include <pthread.h>

static void *launch(void *arg) {
  long id = (long)arg;
  for (int i = 0; i < 1000; ++i) {
    int g = (int)((i + id) % groups_count), d = groups_device(g), sum = 0,
        num = -1;
    cpu_set_t *set = &groups_set[g];
    int bad = 0;
#pragma omp target device(d) map(tofrom : sum, num, bad) firstprivate(set)
    {
      num = omp_get_device_num();
#pragma omp parallel for reduction(+ : sum, bad)
      for (int j = 1; j <= 100; ++j) {
        sum += j;
        bad += !CPU_ISSET(sched_getcpu(), set);
      }
    }
    GROUPS_CHECK(sum == 5050 && num == d && !bad);
  }
  return NULL;
}

int main(int argc, char **argv) {
  groups_setup(argv);
  pthread_t t[2];
  for (long i = 0; i < 2; ++i)
    GROUPS_CHECK(!pthread_create(&t[i], NULL, launch, (void *)i));
  for (int i = 0; i < 2; ++i)
    GROUPS_CHECK(!pthread_join(t[i], NULL));
  printf("soaked\n");
  return 0;
}

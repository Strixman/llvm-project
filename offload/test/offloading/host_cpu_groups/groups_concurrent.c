// REQUIRES: host || riscv64-unknown-linux-gnu
// REQUIRES: host-at-least-2-cpus
// RUN: %libomptarget-compile-run-and-check-generic

// Regions on different groups run at the same time; regions on one group run
// one at a time. Two host threads launch together, first onto different
// groups (each region waits until it sees the other one running), then onto
// the same group (a region never sees another one inside).

// CHECK: different groups overlapped
// CHECK: one group never overlapped

#include "groups.h"
#include <pthread.h>

static int inside[2], seen_other, overlap;

static void *launch(void *arg) {
  int g = (int)(long)arg, d = groups_device(g);
  int *mine = &inside[g], *other = &inside[1 - g], *seen = &seen_other;
#pragma omp target device(d) firstprivate(mine, other, seen)
  {
    __atomic_store_n(mine, 1, __ATOMIC_SEQ_CST);
    // Wait up to 10 s for the other group's region.
    double end = omp_get_wtime() + 10;
    while (!__atomic_load_n(other, __ATOMIC_SEQ_CST) && omp_get_wtime() < end)
      sched_yield();
    if (__atomic_load_n(other, __ATOMIC_SEQ_CST))
      __atomic_fetch_add(seen, 1, __ATOMIC_SEQ_CST);
  }
  return NULL;
}

static void *same(void *arg) {
  int d = groups_device(0), *in = &inside[0], *bad = &overlap;
  for (int r = 0; r < 200; ++r) {
#pragma omp target device(d) firstprivate(in, bad)
    {
      if (__atomic_fetch_add(in, 1, __ATOMIC_SEQ_CST))
        __atomic_store_n(bad, 1, __ATOMIC_SEQ_CST);
      for (int i = 0; i < 1000; ++i)
        sched_yield();
      __atomic_fetch_sub(in, 1, __ATOMIC_SEQ_CST);
    }
  }
  return NULL;
}

int main(int argc, char **argv) {
  groups_setup(argv);
  pthread_t t[2];
  GROUPS_CHECK(groups_count == 2);
  for (long g = 0; g < 2; ++g)
    GROUPS_CHECK(!pthread_create(&t[g], NULL, launch, (void *)g));
  for (int g = 0; g < 2; ++g)
    GROUPS_CHECK(!pthread_join(t[g], NULL));
  GROUPS_CHECK(seen_other == 2);
  printf("different groups overlapped\n");
  inside[0] = 0;
  for (int i = 0; i < 2; ++i)
    GROUPS_CHECK(!pthread_create(&t[i], NULL, same, NULL));
  for (int i = 0; i < 2; ++i)
    GROUPS_CHECK(!pthread_join(t[i], NULL));
  GROUPS_CHECK(!overlap);
  printf("one group never overlapped\n");
  return 0;
}

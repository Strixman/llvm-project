// RUN: %libomp-compile -D_GNU_SOURCE && %libomp-run
// RUN: env KMP_HOT_TEAMS_MAX_LEVEL=2 %libomp-run
// RUN: env OMP_THREAD_LIMIT=12 %libomp-run
// REQUIRES: linux, affinity, multicpu

// Two domain roots and a host root grow, shrink and regrow their teams in
// turn. Every worker always reports its own root's device: pooled threads
// never move between domains or to the host.

#include "cpu_domain.h"
#include <pthread.h>

static pthread_barrier_t step;
static int cpu;

static void grow_shrink(int device) {
  static const int sizes[] = {4, 1, 3, 6, 2, 5};
  for (int i = 0; i < 6; ++i) {
#pragma omp parallel num_threads(sizes[i])
    CHECK(cpu_domain_device_num() == device, "a worker serves another domain");
    pthread_barrier_wait(&step);
  }
}

static void region(void *arg) { grow_shrink((int)(long)arg); }

static void *device_root(void *arg) {
  long device = (long)arg;
  if (cpu_domain_enter(device, &cpu, 1, NULL) != 0)
    abort();
  CHECK(cpu_domain_run(region, arg) == 0, "run failed");
  return 0;
}

static void *host_root(void *arg) {
  (void)arg;
  grow_shrink(-1);
  return 0;
}

int main(void) {
  pthread_t a, b, h;
  cpu = last_cpu();
  if (cpu_domain_prepare() != 0 || pthread_barrier_init(&step, 0, 3) != 0)
    abort();
  pthread_create(&a, 0, device_root, (void *)1L);
  pthread_create(&b, 0, device_root, (void *)2L);
  pthread_create(&h, 0, host_root, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  pthread_join(h, 0);
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

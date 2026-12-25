// RUN: %libomp-compile -D_GNU_SOURCE
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=spread,spread \
// RUN:   OMP_MAX_ACTIVE_LEVELS=2 %libomp-run
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=close,spread \
// RUN:   OMP_MAX_ACTIVE_LEVELS=2 %libomp-run
// RUN: env OMP_PLACES=cores OMP_PROC_BIND=spread,close \
// RUN:   OMP_MAX_ACTIVE_LEVELS=2 %libomp-run
// REQUIRES: linux, affinity, multicpu

// Place inquiries inside a multi-place CPU domain are consistent: every
// thread's place lies in its partition, and partition place numbers lie in
// [0, omp_get_num_places()).

#include "cpu_domain.h"
#include <pthread.h>

#define DEVICE 2

static void check_view(void) {
  int places = omp_get_num_places();
  int n = omp_get_partition_num_places();
  int nums[CPU_SETSIZE];
  CHECK(n >= 1 && n <= places, "partition size outside the domain");
  if (n < 1 || n > places)
    return;
  omp_get_partition_place_nums(nums);
  int me = omp_get_place_num(), found = 0;
  for (int i = 0; i < n; ++i) {
    CHECK(nums[i] >= 0 && nums[i] < places, "partition place outside");
    found |= nums[i] == me;
  }
  CHECK(found, "thread's place is not in its partition");
  CHECK(omp_get_device_num() == DEVICE, "wrong device number");
}

static void region(void *arg) {
  (void)arg;
  check_view();
#pragma omp parallel num_threads(2)
  {
#pragma omp critical
    check_view();
#pragma omp parallel num_threads(2)
#pragma omp critical
    check_view();
  }
}

static void *device_root(void *arg) {
  (void)arg;
  cpu_set_t s;
  int cpus[CPU_SETSIZE], n = 0;
  sched_getaffinity(0, sizeof(s), &s);
  for (int i = 0; i < CPU_SETSIZE; ++i)
    if (CPU_ISSET(i, &s))
      cpus[n++] = i;
  CHECK(cpu_domain_enter(DEVICE, cpus, n, NULL) == 0, "enter failed");
  CHECK(cpu_domain_run(region, 0) == 0, "run failed");
  return 0;
}

int main(void) {
  pthread_t t;
  CHECK(cpu_domain_prepare() == 0, "prepare failed");
  pthread_create(&t, 0, device_root, 0);
  pthread_join(t, 0);
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

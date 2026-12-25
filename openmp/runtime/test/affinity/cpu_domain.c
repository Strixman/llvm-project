// RUN: %libomp-compile -D_GNU_SOURCE
// RUN: %libomp-run
// RUN: env OMP_PROC_BIND=true %libomp-run
// RUN: env OMP_PROC_BIND=close OMP_PLACES=cores %libomp-run
// RUN: env OMP_PROC_BIND=spread OMP_PLACES=threads %libomp-run
// RUN: env OMP_PROC_BIND=close,spread OMP_PLACES=threads %libomp-run
// RUN: env OMP_PROC_BIND=primary %libomp-run
// RUN: env KMP_AFFINITY=compact %libomp-run
// RUN: env KMP_AFFINITY=scatter %libomp-run
// RUN: env KMP_AFFINITY=compact,reset %libomp-run
// RUN: env KMP_AFFINITY=balanced %libomp-run
// RUN: env KMP_AFFINITY=none %libomp-run
// RUN: env KMP_TOPOLOGY_METHOD=all %libomp-run
// RUN: env OMP_PLACES={0,1} OMP_PROC_BIND=close %libomp-run
// RUN: env KMP_HOT_TEAMS_MAX_LEVEL=2 OMP_PROC_BIND=true %libomp-run
// RUN: env OMP_WAIT_POLICY=active %libomp-run
// RUN: env OMP_WAIT_POLICY=passive %libomp-run
// RUN: env OMP_NUM_THREADS_DEV_1=2 %libomp-run 2
// RUN: env OMP_NUM_THREADS_DEV=3 OMP_NUM_THREADS=1 %libomp-run 3
// RUN: env OMP_NUM_THREADS_ALL=2 %libomp-run 2
// RUN: env OMP_NUM_THREADS=5,4 OMP_NUM_THREADS_DEV=2,3 %libomp-run 2 3
// RUN: env OMP_NUM_THREADS=5,4 %libomp-run 1 1
// RUN: env OMP_NUM_THREADS_DEV=2bad %libomp-run 1
// REQUIRES: linux, affinity, multicpu

// A root thread that enters a CPU domain, and every worker it creates, stays
// on the domain's CPUs; pooled threads never move between domains; inquiries
// inside the domain describe the domain.

#include "cpu_domain.h"
#include <pthread.h>

#define DEVICE 1
static cpu_set_t domain_set;
static int domain_cpu, expected_nthreads, expected_nested = -1;

static void *host_root(void *arg) {
  (void)arg;
#pragma omp parallel num_threads(3)
  {
    CHECK(cpu_domain_device_num() == -1, "host thread has a device");
    CHECK(omp_get_device_num() == omp_get_initial_device(),
          "host thread reports a device");
  }
  return 0;
}

static void region(void *arg) {
  (void)arg;
  CHECK(inside(&domain_set), "root outside its domain");
  CHECK(omp_get_max_threads() == expected_nthreads, "wrong default team size");
  CHECK(omp_get_num_procs() == 1, "num_procs is not the domain's");
  CHECK(omp_get_device_num() == DEVICE, "root reports wrong device number");
  int places = omp_get_num_places();
  CHECK(places == 0 || places == 1, "num_places is not the domain's");
  int place = omp_get_place_num();
  CHECK(place == -1 || place < places, "place number outside the domain");
  if (places == 1) {
    int ids[1] = {-1};
    CHECK(omp_get_place_num_procs(0) == 1, "domain place size");
    omp_get_place_proc_ids(0, ids);
    CHECK(ids[0] == domain_cpu, "domain place CPU");
    CHECK(omp_get_partition_num_places() == 1, "domain partition size");
    ids[0] = -1;
    omp_get_partition_place_nums(ids);
    CHECK(ids[0] == 0, "domain partition place");
  } else {
    CHECK(omp_get_partition_num_places() == 0, "partition without places");
  }
#pragma omp parallel num_threads(3)
  {
    CHECK(inside(&domain_set), "worker outside its domain");
    CHECK(cpu_domain_device_num() == DEVICE, "wrong device number");
    CHECK(omp_get_device_num() == DEVICE, "worker reports wrong device");
    // The next level's thread count comes from the device's list only.
    CHECK(expected_nested < 0 || omp_get_max_threads() == expected_nested,
          "nested level used a list other than the device's");
#pragma omp parallel num_threads(2)
    CHECK(inside(&domain_set), "nested worker outside its domain");
  }
#pragma omp teams num_teams(2)
#pragma omp parallel
  CHECK(omp_get_num_threads() == 1, "teams default exceeds domain CPUs");
}

static void *device_root(void *arg) {
  (void)arg;
  int bad[] = {CPU_SETSIZE * 4};
  CHECK(cpu_domain_enter(DEVICE, bad, 1, NULL) == 2, "bad CPU accepted");
  CHECK(cpu_domain_enter(-1, &domain_cpu, 1, NULL) == 2,
        "negative device number accepted");
  CHECK(cpu_domain_run(region, 0) == 3, "run before enter accepted");
  CHECK(cpu_domain_enter(DEVICE, &domain_cpu, 1, NULL) == 0, "enter failed");
  CHECK(cpu_domain_enter(DEVICE, &domain_cpu, 1, NULL) == 3,
        "second enter accepted");
  for (int r = 0; r < 3; ++r)
    CHECK(cpu_domain_run(region, 0) == 0, "run failed");
  CHECK(inside(&domain_set), "root left its domain");
  return 0;
}

static void *late_root(void *arg) {
  (void)arg;
  // Keep the fork observable even when empty regions are optimized away.
#pragma omp parallel num_threads(2)
  {
    CHECK(cpu_domain_device_num() == -1, "late root already in a domain");
  }
  CHECK(cpu_domain_enter(DEVICE, &domain_cpu, 1, NULL) == 3,
        "enter accepted after a parallel region");
  return 0;
}

int main(int argc, char **argv) {
  expected_nthreads = argc > 1 ? atoi(argv[1]) : 1;
  expected_nested = argc > 2 ? atoi(argv[2]) : -1;
  pthread_t t;
  domain_cpu = last_cpu();
  CPU_ZERO(&domain_set);
  CPU_SET(domain_cpu, &domain_set);
  CHECK(cpu_domain_prepare() == 0, "prepare failed");
  int host_procs = omp_get_num_procs();

  pthread_create(&t, 0, host_root, 0); // pooled host workers
  pthread_join(t, 0);
  pthread_create(&t, 0, device_root, 0);
  pthread_join(t, 0);
  pthread_create(&t, 0, host_root, 0); // pooled domain workers
  pthread_join(t, 0);

  int any_outside = 0;
#pragma omp parallel num_threads(2) reduction(| : any_outside)
  any_outside |= !inside(&domain_set);
  CHECK(any_outside || getenv("OMP_PROC_BIND") || getenv("OMP_PLACES"),
        "host team confined to the domain");
  CHECK(omp_get_num_procs() == host_procs, "host num_procs changed");

  pthread_create(&t, 0, late_root, 0);
  pthread_join(t, 0);
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

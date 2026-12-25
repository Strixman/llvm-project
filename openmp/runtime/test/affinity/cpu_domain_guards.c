// RUN: %libomp-compile -D_GNU_SOURCE && %libomp-run
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=close %libomp-run
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=spread %libomp-run
// REQUIRES: linux, affinity, multicpu

// Calls that would break a CPU domain are refused or answered correctly: a
// nested run, kmp_set_affinity on a domain thread, and
// omp_is_initial_device() reached through a function pointer.

#include "cpu_domain.h"
#include <pthread.h>

extern int kmp_set_thread_affinity_mask_initial(void);

static cpu_set_t domain_set;
static int domain_cpu, inner_ran;

static void inner(void *arg) {
  (void)arg;
  CHECK(inside(&domain_set), "root escaped on reuse");
  inner_ran = 1;
  omp_set_num_threads(7);
}

static void outer(void *arg) {
  (void)arg;
  int before = omp_get_max_threads();
  CHECK(cpu_domain_run(inner, 0) == 3, "nested run not BUSY");
  CHECK(!inner_ran, "nested run called its function");
  CHECK(omp_get_max_threads() == before, "nested run changed the region");

  int (*is_initial)(void) = omp_is_initial_device;
  CHECK(is_initial() == 0, "indirect omp_is_initial_device() is not 0");

  kmp_affinity_mask_t m;
  kmp_create_affinity_mask(&m);
  kmp_set_affinity_mask_proc(domain_cpu, &m);
  CHECK(kmp_set_affinity(&m) != 0, "kmp_set_affinity accepted on the root");
  kmp_destroy_affinity_mask(&m);
  CHECK(kmp_set_thread_affinity_mask_initial() != 0, "root reset accepted");
  CHECK(inside(&domain_set), "root left its domain");
#pragma omp parallel num_threads(2)
  {
    kmp_affinity_mask_t w;
    kmp_create_affinity_mask(&w);
    kmp_set_affinity_mask_proc(0, &w);
    CHECK(kmp_set_affinity(&w) != 0, "kmp_set_affinity accepted on a worker");
    kmp_destroy_affinity_mask(&w);
    CHECK(kmp_set_thread_affinity_mask_initial() != 0, "worker reset accepted");
    CHECK(inside(&domain_set), "worker left its domain");
  }
}

static void *device_root(void *arg) {
  (void)arg;
  if (cpu_domain_enter(1, &domain_cpu, 1, NULL) != 0)
    abort();
  CHECK(cpu_domain_run(outer, 0) == 0, "run failed");
  // After a region, run works again.
  inner_ran = 0;
  CHECK(cpu_domain_run(inner, 0) == 0 && inner_ran, "run after run");
  return 0;
}

int main(void) {
  pthread_t t;
  domain_cpu = last_cpu();
  CPU_ZERO(&domain_set);
  CPU_SET(domain_cpu, &domain_set);
  if (cpu_domain_prepare() != 0 || pthread_create(&t, 0, device_root, 0) != 0)
    abort();
  pthread_join(t, 0);
  int (*is_initial)(void) = omp_is_initial_device;
  CHECK(is_initial() == 1, "host thread is not the initial device");
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

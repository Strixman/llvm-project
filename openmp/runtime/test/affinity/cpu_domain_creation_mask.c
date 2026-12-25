// RUN: %libomp-compile -D_GNU_SOURCE -ldl && %libomp-run
// RUN: env KMP_HOT_TEAMS_MAX_LEVEL=2 %libomp-run
// REQUIRES: linux, affinity, multicpu

// When a domain team grows, libomp creates its workers with the creating
// thread's mask. That mask must stay inside the domain at every creation;
// libomp otherwise widens it to its full mask for a moment, which would move
// a device root, and start its workers, outside the domain.

#include "cpu_domain.h"
#include <dlfcn.h>
#include <pthread.h>

typedef int (*create_fn)(pthread_t *, const pthread_attr_t *, void *(*)(void *),
                         void *);
static create_fn next_create;
static __thread int watching;
static int domain_cpu, creations, outside;

int pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*f)(void *),
                   void *p) {
  if (watching) {
    cpu_set_t s;
    if (sched_getaffinity(0, sizeof(s), &s) != 0)
      abort();
    __atomic_fetch_add(&creations, 1, __ATOMIC_RELAXED);
    if (CPU_COUNT(&s) != 1 || !CPU_ISSET(domain_cpu, &s))
      __atomic_fetch_add(&outside, 1, __ATOMIC_RELAXED);
  }
  return next_create(t, a, f, p);
}

static void region(void *arg) {
  (void)arg;
  watching = 1;
  int n = 0;
#pragma omp parallel num_threads(4) reduction(+ : n)
  {
    n += sched_getcpu() == domain_cpu;
#pragma omp parallel num_threads(2)
    {
    }
  }
  watching = 0;
  CHECK(n == 4, "a worker ran outside the domain");
}

static void *device_root(void *arg) {
  (void)arg;
  CHECK(cpu_domain_enter(1, &domain_cpu, 1, NULL) == 0, "enter failed");
  CHECK(cpu_domain_run(region, 0) == 0, "run failed");
  return 0;
}

int main(void) {
  next_create = (create_fn)dlsym(RTLD_NEXT, "pthread_create");
  if (!next_create)
    abort();
  domain_cpu = last_cpu();
  pthread_t t;
  if (cpu_domain_prepare() != 0 || next_create(&t, 0, device_root, 0) != 0)
    abort();
  pthread_join(t, 0);
  CHECK(creations >= 3, "no worker creation was observed");
  CHECK(outside == 0, "a worker was created with a mask outside the domain");
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

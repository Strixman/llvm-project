// RUN: %libomp-compile -D_GNU_SOURCE && %libomp-run
// REQUIRES: linux, affinity, multicpu
#include "cpu_domain.h"
#include <pthread.h>

static int cpu;
static pthread_barrier_t step;
static void *hold(void *unused) {
  if (cpu_domain_enter(1, &cpu, 1, NULL))
    abort();
  pthread_barrier_wait(&step);
  pthread_barrier_wait(&step);
  return NULL;
}
static void *check(void *unused) {
  unsigned char yes = 1;
  CHECK(cpu_domain_enter(2, &cpu, 1, &yes) == 3, "changed admission mode");
  CHECK(!cpu_domain_enter(2, &cpu, 1, NULL), "ordinary replacement failed");
  return NULL;
}
int main(void) {
  cpu = last_cpu();
  pthread_t t;
  if (cpu_domain_prepare() || pthread_barrier_init(&step, NULL, 2) ||
      pthread_create(&t, NULL, hold, NULL))
    abort();
  pthread_barrier_wait(&step);
  CHECK(cpu_domain_enter(1, &cpu, 1, NULL) == 3, "two roots for one device");
  pthread_barrier_wait(&step);
  if (pthread_join(t, NULL) || pthread_create(&t, NULL, check, NULL) ||
      pthread_join(t, NULL))
    abort();
  pthread_barrier_destroy(&step);
  return failures != 0;
}

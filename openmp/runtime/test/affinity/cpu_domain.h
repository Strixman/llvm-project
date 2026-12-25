// Shared helpers for the CPU-domain tests. Not a test.
#ifndef CPU_DOMAIN_H
#define CPU_DOMAIN_H

#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>

#include <stddef.h>

#include "../../src/kmp_cpu_domain.h"
typedef kmp_cpu_local_region_t cpu_local_region_t;

extern const kmp_cpu_domain_interface_t *
__kmpc_get_cpu_domain_interface(uint32_t version);
#define DOMAIN_API                                                             \
  __kmpc_get_cpu_domain_interface(KMP_CPU_DOMAIN_INTERFACE_VERSION)

static inline int cpu_domain_prepare(void) { return DOMAIN_API->prepare(); }
static inline int cpu_domain_enter(int device_num, const int *cpus,
                                   int num_cpus,
                                   const unsigned char *admitted) {
  return DOMAIN_API->enter(device_num, cpus, num_cpus, admitted);
}
static inline int cpu_domain_run(void (*fn)(void *), void *arg) {
  return DOMAIN_API->run(fn, arg);
}
static inline int cpu_domain_device_num(void) {
  return DOMAIN_API->thread_device_num();
}

static int failures;
#define CHECK(c, msg)                                                          \
  do {                                                                         \
    if (!(c)) {                                                                \
      _Pragma("omp atomic") failures++;                                        \
      fprintf(stderr, "error: line %d: %s\n", __LINE__, msg);                  \
    }                                                                          \
  } while (0)

// Every CPU the calling thread may run on is in 'set'.
static int inside(const cpu_set_t *set) {
  cpu_set_t self;
  sched_getaffinity(0, sizeof(self), &self);
  for (int i = 0; i < CPU_SETSIZE; ++i)
    if (CPU_ISSET(i, &self) && !CPU_ISSET(i, set))
      return 0;
  return 1;
}

// The last CPU the process may use.
static int last_cpu(void) {
  cpu_set_t s;
  int last = -1;
  sched_getaffinity(0, sizeof(s), &s);
  for (int i = 0; i < CPU_SETSIZE; ++i)
    if (CPU_ISSET(i, &s))
      last = i;
  return last;
}

#endif

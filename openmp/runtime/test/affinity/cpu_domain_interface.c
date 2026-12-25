// RUN: %libomp-compile -D_GNU_SOURCE && %libomp-run default 0
// RUN: env KMP_BLOCKTIME=200us %libomp-run 200 0
// RUN: env KMP_BLOCKTIME=200ms %libomp-run 200000 0
// RUN: env KMP_BLOCKTIME=40 OMP_WAIT_POLICY=passive %libomp-run 40000 0
// RUN: env OMP_WAIT_POLICY=passive %libomp-run 0 0
// RUN: env KMP_BLOCKTIME=infinite %libomp-run -1 0
// RUN: env OMP_STACKSIZE=3M %libomp-run default 3145728
// REQUIRES: linux, affinity

// The CPU-domain interface table: its version and size, the identity of the
// runtime, the wait time (always in microseconds, whatever unit
// KMP_BLOCKTIME was given in) and stack size that device roots use, and the
// start-up CPU set, which a thread bound to one CPU still sees whole.

#include "cpu_domain.h"
#include <pthread.h>
#include <string.h>
#if defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#endif

void __kmpc_fork_call(void *, int, void *, ...);

// Match KMP_DEFAULT_BLOCKTIME independently of the table under test.
static int default_wait_us(void) {
#if defined(__i386__) || defined(__x86_64__)
  unsigned a, b, c, d;
  if (__get_cpuid_max(0, NULL) > 7 && __get_cpuid_count(7, 0, &a, &b, &c, &d) &&
      (d & (1u << 15)))
    return 0;
#endif
  return 200000;
}

int main(int argc, char **argv) {
  if (argc < 3)
    return EXIT_FAILURE;
  int want_wait =
      !strcmp(argv[1], "default") ? default_wait_us() : atoi(argv[1]);
  long want_stack = atol(argv[2]);
  CHECK(!__kmpc_get_cpu_domain_interface(0), "invalid version accepted");
  CHECK(!__kmpc_get_cpu_domain_interface(UINT32_MAX),
        "unknown version accepted");
  CHECK(DOMAIN_API->version == KMP_CPU_DOMAIN_INTERFACE_VERSION,
        "unexpected interface version");
  CHECK(DOMAIN_API->size == sizeof(kmp_cpu_domain_interface_t),
        "unexpected interface size");
  CHECK(DOMAIN_API->fork_call == (void *)&__kmpc_fork_call,
        "table from another runtime");
  int wait = DOMAIN_API->wait_time_us();
  if (wait != want_wait)
    fprintf(stderr, "wait time %d us, expected %d\n", wait, want_wait);
  CHECK(wait == want_wait, "wrong wait time");
  if (want_stack)
    CHECK((long)DOMAIN_API->stack_size() == want_stack, "wrong stack size");
  else
    CHECK(DOMAIN_API->stack_size() > 0, "no stack size");

  cpu_set_t start;
  CHECK(sched_getaffinity(0, sizeof(start), &start) == 0, "no affinity");
  CHECK(DOMAIN_API->cpu_allowed(0) == 0, "start-up set before prepare");
  CHECK(cpu_domain_prepare() == 0, "prepare failed");
  // More threads than CPUs do not change how long OpenMP waits spin.
#pragma omp parallel num_threads(omp_get_num_procs() + 1)
  {
  }
  CHECK(DOMAIN_API->wait_time_us() == want_wait, "the wait turned passive");

  // Narrow this thread to one CPU: the answer must not change.
  cpu_set_t one;
  CPU_ZERO(&one);
  CPU_SET(last_cpu(), &one);
  CHECK(pthread_setaffinity_np(pthread_self(), sizeof(one), &one) == 0,
        "bind failed");
  for (int c = 0; c < CPU_SETSIZE; ++c)
    CHECK(DOMAIN_API->cpu_allowed(c) == (CPU_ISSET(c, &start) ? 1 : 0),
          "wrong start-up set");
  CHECK(DOMAIN_API->cpu_allowed(-1) == 0, "negative CPU allowed");
  CHECK(DOMAIN_API->cpu_allowed(1 << 30) == 0, "huge CPU allowed");
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

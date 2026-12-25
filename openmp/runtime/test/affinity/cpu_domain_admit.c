// RUN: %libomp-compile -D_GNU_SOURCE && %libomp-run
// RUN: env KMP_AFFINITY=norespect,none %libomp-run
// RUN: env KMP_AFFINITY=norespect,compact %libomp-run
// REQUIRES: linux, affinity, multicpu

// Even with KMP_AFFINITY=norespect, domains must stay inside the startup
// mask. Re-exec with one CPU to exercise both valid and invalid requests.

#include "cpu_domain.h"
#include <pthread.h>
#include <string.h>
#include <unistd.h>

static int inside_cpu, outside_cpu;

static void *device_root(void *arg) {
  (void)arg;
  int both[2] = {inside_cpu, outside_cpu};
  CHECK(cpu_domain_enter(7, &outside_cpu, 1) == 2, "outside CPU accepted");
  CHECK(cpu_domain_enter(7, both, 2) == 2, "mixed mask accepted");
  CHECK(cpu_domain_enter(7, &inside_cpu, 1) == 0, "valid CPU refused");
  CHECK(sched_getcpu() == inside_cpu, "root outside its domain");
  CHECK(cpu_domain_device_num() == 7, "device number not the one passed");
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    // Parent: keep only the first CPU, remember the last, re-execute.
    cpu_set_t s, one;
    sched_getaffinity(0, sizeof(s), &s);
    int first = -1, last = -1;
    for (int i = 0; i < CPU_SETSIZE; ++i)
      if (CPU_ISSET(i, &s)) {
        if (first < 0)
          first = i;
        last = i;
      }
    if (first == last)
      return EXIT_SUCCESS; // nothing to test with one CPU
    CPU_ZERO(&one);
    CPU_SET(first, &one);
    if (sched_setaffinity(0, sizeof(one), &one) != 0)
      abort();
    char a1[16], a2[16];
    snprintf(a1, sizeof(a1), "%d", first);
    snprintf(a2, sizeof(a2), "%d", last);
    execl("/proc/self/exe", argv[0], a1, a2, (char *)NULL);
    abort();
  }
  inside_cpu = atoi(argv[1]);
  outside_cpu = atoi(argv[2]);
  if (cpu_domain_prepare() != 0)
    abort();
  pthread_t t;
  if (pthread_create(&t, 0, device_root, 0) != 0)
    abort();
  pthread_join(t, 0);
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

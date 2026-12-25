// clang-format off
// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %clang-generic -D_GNU_SOURCE %s -o %t -Wl,--no-as-needed -lomp -lomptarget
// RUN: %libomptarget-run-generic
// RUN: %clang-generic -D_GNU_SOURCE %s -o %t -Wl,--no-as-needed -lomptarget -lomp
// RUN: %libomptarget-run-generic
// RUN: env OMP_TARGET_OFFLOAD=DEFAULT %libomptarget-run-fail-generic kernel 2>&1 | %fcheck-generic
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %libomptarget-run-fail-generic data 2>&1 | %fcheck-generic
// RUN: %clang-generic -D_GNU_SOURCE %s -o %t -Wl,--no-as-needed -lomp -lomptarget
// RUN: %libomptarget-run-generic groups 2>&1 | %fcheck-generic --check-prefix=GROUPS
// RUN: %clang-generic -D_GNU_SOURCE %s -o %t -Wl,--no-as-needed -lomptarget -lomp
// RUN: %libomptarget-run-generic groups 2>&1 | %fcheck-generic --check-prefix=GROUPS
// CHECK: target construct reached from inside a CPU-group device region
// GROUPS: groups: number and UID round trip in every group
// clang-format on

#include "../../../include/Shared/CPUDomain.h"
#include "groups.h"
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Exercise libomptarget with the same libomp domain as a plugin root, without
// requiring a particular device plugin to create that root.
static const kmp_cpu_domain_interface_t *domain;
static int device;
static const char *mode;
static int (*volatile query)(void) = omp_get_device_num;

static void region(void *unused) {
  int direct = omp_get_device_num(), indirect = query();
  const char *uid = omp_get_uid_from_device(device);
  fprintf(stderr, "expected %d, direct %d, indirect %d\n", device, direct,
          indirect);
  int x = 1;
  if (!strcmp(mode, "kernel")) {
#pragma omp target map(tofrom : x)
    ++x;
    exit(2);
  }
  if (!strcmp(mode, "data")) {
#pragma omp target data map(tofrom : x)
    ++x;
    exit(2);
  }
  if (direct != device || indirect != device || !uid ||
      omp_get_device_from_uid(uid) != device)
    abort();
#pragma omp parallel num_threads(2)
  if (omp_get_device_num() != device || query() != device)
    abort();
}

static void *root(void *arg) {
  if (domain->enter(device, arg, 1, NULL) || domain->run(region, NULL))
    abort();
  return NULL;
}

// On real group devices: the number inside each group's region, directly
// and through a pointer, on the root and on workers, and its UID round trip.
static int real_groups(char **argv) {
  groups_setup(argv);
  for (int g = 0; g < groups_count; ++g) {
    int d = groups_device(g), bad = 0;
    const char *uid = omp_get_uid_from_device(d);
#pragma omp target device(d) map(tofrom : bad) firstprivate(uid, d)
    {
      bad += omp_get_device_num() != d || query() != d ||
             omp_get_device_from_uid(uid) != d;
#pragma omp parallel num_threads(2) reduction(+ : bad)
      bad += omp_get_device_num() != d || query() != d;
    }
    GROUPS_CHECK(!bad);
  }
  printf("groups: number and UID round trip in every group\n");
  return 0;
}

int main(int argc, char **argv) {
  mode = argc > 1 ? argv[1] : "";
  if (!strcmp(mode, "groups"))
    return real_groups(argv);
  int cpu = sched_getcpu();
  if (cpu < 0 || !__kmpc_get_cpu_domain_interface)
    abort();
  domain = __kmpc_get_cpu_domain_interface(KMP_CPU_DOMAIN_INTERFACE_VERSION);
  if (!domain || domain->prepare() || omp_get_num_devices() < 1)
    abort();
  for (device = 0; device < omp_get_num_devices(); ++device) {
    pthread_t t;
    if (pthread_create(&t, NULL, root, &cpu) || pthread_join(t, NULL))
      abort();
  }
  return omp_get_device_num() != omp_get_initial_device();
}

// REQUIRES: host || riscv64-unknown-linux-gnu
// On RISC-V no group is published until images are checked against the
// groups' CPUs.
// XFAIL: riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: env LIBOMPTARGET_HOST_CPU_GROUPS='a.b:0' %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --check-prefixes=NAME,NONE
// RUN: env LIBOMPTARGET_HOST_CPU_GROUPS='a:0;a:1' %libomptarget-run-generic \
// RUN:   2>&1 | %fcheck-generic --check-prefixes=REPEAT,NONE
// RUN: env LIBOMPTARGET_HOST_CPU_GROUPS='a:0;b:0' %libomptarget-run-generic \
// RUN:   2>&1 | %fcheck-generic --check-prefixes=OVERLAP,NONE
// RUN: env LIBOMPTARGET_HOST_CPU_GROUPS='a:999999' %libomptarget-run-generic \
// RUN:   2>&1 | %fcheck-generic --check-prefixes=POSSIBLE,NONE
// RUN: env LIBOMPTARGET_HOST_CPU_GROUPS='a:5-3' %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --check-prefixes=DESCENDING,NONE
// RUN: env LIBOMPTARGET_HOST_CPU_GROUPS='a:' %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --check-prefixes=EMPTY,NONE
// RUN: env LIBOMPTARGET_HOST_CPU_GROUPS='a0' %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --check-prefixes=COLON,NONE
// RUN: env LIBOMPTARGET_HOST_CPU_GROUPS=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:0 \
// RUN:   %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --check-prefixes=LONG,NONE
// RUN: env LIBOMPTARGET_HOST_CPU_GROUPS='a:1,,2' %libomptarget-run-generic \
// RUN:   2>&1 | %fcheck-generic --check-prefixes=TOKEN,NONE
// RUN: env LIBOMPTARGET_HOST_CPU_GROUPS='a:3x' %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --check-prefixes=GARBAGE,NONE
// RUN: %libomptarget-run-generic valid 2>&1 | %fcheck-generic --check-prefix=VALID

// Each refused variable prints one error naming the token and the rule, and
// leaves the host plugin with no device. A valid variable gives one device per
// group, in order, with UID <plugin>-cpugroup-<name>.

// NAME: refused: group name 'a.b' must have 1 to 32 characters
// REPEAT: refused: group name 'a' is repeated
// OVERLAP: refused: CPU 0 is in groups 'a' and 'b'
// POSSIBLE: refused: group 'a': '999999' in CPU list '999999' is not a CPU ID or range of possible CPUs
// DESCENDING: refused: group 'a': range '5-3' in CPU list '5-3' is not ascending
// EMPTY: refused: group 'a': empty CPU list
// COLON: refused: group 'a0' has no ':' between its name and CPU list
// LONG: refused: group name 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' must have 1 to 32 characters
// TOKEN: refused: group 'a': empty token in CPU list '1,,2'
// GARBAGE: refused: group 'a': '3x' in CPU list '3x' is not a CPU ID or range of possible CPUs
// NONE-NEXT: devices 0

// VALID-NOT: error
// VALID: valid groups: [[N:[12]]] devices, UIDs match

#define _GNU_SOURCE
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__x86_64__)
#define PLUGIN "x86_64"
#elif defined(__aarch64__)
#define PLUGIN "aarch64"
#elif defined(__riscv) && __riscv_xlen == 64
#define PLUGIN "riscv64"
#else
#define PLUGIN "unknown"
#endif

static const char *names[] = {"first", "second"};

int main(int argc, char **argv) {
  if (argc > 1 && !strcmp(argv[1], "valid")) {
    // Build the groups from this process's own CPUs, then run again with them.
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set))
      return 1;
    char value[64] = "";
    int groups = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE && groups < 2; ++cpu) {
      if (!CPU_ISSET(cpu, &set))
        continue;
      size_t used = strlen(value);
      snprintf(value + used, sizeof(value) - used, "%s%s:%d", groups ? ";" : "",
               names[groups], cpu);
      ++groups;
    }
    char count[2] = {(char)('0' + groups), 0};
    if (setenv("LIBOMPTARGET_HOST_CPU_GROUPS", value, 1))
      return 1;
    char *args[] = {argv[0], "check", count, NULL};
    execv("/proc/self/exe", args);
    return 1;
  }
  int n = omp_get_num_devices();
  if (argc > 2 && !strcmp(argv[1], "check")) {
    int expected = atoi(argv[2]);
    if (n != expected)
      return printf("expected %d devices, got %d\n", expected, n), 1;
    for (int i = 0; i < n; ++i) {
      char uid[64];
      snprintf(uid, sizeof(uid), PLUGIN "-cpugroup-%s", names[i]);
      const char *got = omp_get_uid_from_device(i);
      if (!got || strcmp(got, uid) || omp_get_device_from_uid(uid) != i)
        return printf("device %d: UID %s\n", i, got ? got : "(null)"), 1;
    }
    printf("valid groups: %d devices, UIDs match\n", n);
    return 0;
  }
  printf("devices %d\n", n);
  return 0;
}

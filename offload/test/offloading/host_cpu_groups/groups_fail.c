// clang-format off
// REQUIRES: host || riscv64-unknown-linux-gnu
// REQUIRES: host-at-least-4-cpus
// RUN: %clang -shared -fPIC -DSHIM %s -o %t.so -ldl
// RUN: %libomptarget-compile-generic
// RUN: env GROUPS_SHIM=%t.so %libomptarget-run-generic 2>&1 | %fcheck-generic
// clang-format on

// A group that passed validation but whose CPUs the kernel will not bind
// fails with its message, and the other group keeps working. The shim makes
// sched_setaffinity refuse group b's CPUs, as a cpuset that lacks them would.
// Each launch on b stops its process (the policy is mandatory once devices
// exist), so each case runs in a child of its own; that later launches return
// the same message is checked by RootQueueTest.

// CHECK: group a: 1
// CHECK: libomp could not bind its root to CPUs
// CHECK: group b refused
// CHECK: group a after b: 1

#ifdef SHIM
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <sched.h>
#include <stdarg.h>
#include <stdlib.h>
#include <sys/syscall.h>

// Refuse exactly the mask of group b (GROUPS_FAIL_MASK, a CPU list), which
// only its root binds to. Topology detection binds one CPU at a time, and
// group b has at least two, so nothing else is refused.
static int refused(size_t size, const cpu_set_t *mask) {
  const char *list = getenv("GROUPS_FAIL_MASK");
  if (!list)
    return 0;
  cpu_set_t want;
  CPU_ZERO(&want);
  for (char *end; *list; list = *end ? end + 1 : end)
    CPU_SET(strtol(list, &end, 10), &want);
  for (int cpu = 0; cpu < (int)(8 * size) && cpu < CPU_SETSIZE; ++cpu)
    if (!!CPU_ISSET_S(cpu, size, mask) != !!CPU_ISSET(cpu, &want))
      return 0;
  return 1;
}

long syscall(long n, ...) {
  va_list ap;
  va_start(ap, n);
  long a[6];
  for (int i = 0; i < 6; ++i)
    a[i] = va_arg(ap, long);
  va_end(ap);
  if (n == SYS_sched_setaffinity &&
      refused((size_t)a[1], (const cpu_set_t *)a[2])) {
    errno = EINVAL;
    return -1;
  }
  long (*real)(long, ...) = (long (*)(long, ...))dlsym(RTLD_NEXT, "syscall");
  return real(n, a[0], a[1], a[2], a[3], a[4], a[5]);
}
#else
#include "groups.h"
#include <sys/wait.h>

static int launch(int d) {
  int on = 0;
#pragma omp target device(d) map(from : on)
  on = !omp_is_initial_device();
  return on;
}

static int child(char **argv, const char *mode) {
  fflush(NULL);
  pid_t pid = fork();
  GROUPS_CHECK(pid >= 0);
  if (!pid) {
    char *args[] = {argv[0], (char *)mode, NULL};
    execv("/proc/self/exe", args);
    _exit(1);
  }
  int status;
  GROUPS_CHECK(waitpid(pid, &status, 0) == pid);
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128;
}

int main(int argc, char **argv) {
  if (argc > 1) {
    groups_setup(argv);
    if (!strcmp(argv[1], "a"))
      return !launch(groups_device(0));
    // b fails; nothing after it runs.
    launch(groups_device(1));
    return 0;
  }
  // First run: give the shim group b's CPUs, preload it into the children,
  // then run each case.
  groups_split();
  GROUPS_CHECK(groups_count == 2 && CPU_COUNT(&groups_set[1]) >= 2);
  char list[16 * CPU_SETSIZE] = "";
  for (int c = 0, n = 0; c < CPU_SETSIZE; ++c)
    if (CPU_ISSET(c, &groups_set[1]))
      n += snprintf(list + n, sizeof(list) - n, "%s%d", n ? "," : "", c);
  setenv("GROUPS_FAIL_MASK", list, 1);
  setenv("LD_PRELOAD", getenv("GROUPS_SHIM"), 1);
  printf("group a: %d\n", child(argv, "a") == 0);
  if (child(argv, "b") != 0)
    printf("group b refused\n");
  printf("group a after b: %d\n", child(argv, "a") == 0);
  return 0;
}
#endif

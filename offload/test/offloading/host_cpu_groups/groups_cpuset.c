// REQUIRES: host || riscv64-unknown-linux-gnu
// On RISC-V no group is published until images are checked against the
// groups' CPUs.
// XFAIL: riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic

// Authorization comes from the CPU set the process started with. Started on
// one CPU (as under taskset), a group naming another CPU of the machine is
// refused; a group naming the start-up CPU is accepted.

// CHECK: refused: CPU [[CPU:[0-9]+]] of group 'other' is not in the CPU set this process started with, and no platform admits it
// CHECK-NEXT: other: 0 devices
// CHECK-NOT: error
// CHECK: own: 1 devices

#define _GNU_SOURCE
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int run(char **argv, const char *name, int start, int cpu) {
  fflush(NULL);
  pid_t pid = fork();
  if (pid < 0)
    return 1;
  if (pid == 0) {
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(start, &one);
    char value[64];
    snprintf(value, sizeof(value), "%s:%d", name, cpu);
    if (sched_setaffinity(0, sizeof(one), &one) ||
        setenv("LIBOMPTARGET_HOST_CPU_GROUPS", value, 1))
      _exit(1);
    char *args[] = {argv[0], (char *)name, NULL};
    execv("/proc/self/exe", args);
    _exit(1);
  }
  int status;
  return waitpid(pid, &status, 0) != pid || !WIFEXITED(status) ||
         WEXITSTATUS(status);
}

int main(int argc, char **argv) {
  if (argc > 1) {
    printf("%s: %d devices\n", argv[1], omp_get_num_devices());
    return 0;
  }
  cpu_set_t set;
  int cpus[2], n = 0;
  if (sched_getaffinity(0, sizeof(set), &set))
    return 1;
  for (int cpu = 0; cpu < CPU_SETSIZE && n < 2; ++cpu)
    if (CPU_ISSET(cpu, &set))
      cpus[n++] = cpu;
  if (n < 2)
    return puts("needs two CPUs"), 1;
  return run(argv, "other", cpus[0], cpus[1]) ||
         run(argv, "own", cpus[0], cpus[0]);
}

// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: env KMP_BLOCKTIME=1000ms %libomptarget-run-generic spin \
// RUN:   | %fcheck-generic
// RUN: env OMP_WAIT_POLICY=passive %libomptarget-run-generic sleep \
// RUN:   | %fcheck-generic

// A group root waits for its next region as libomp's threads do: it spins
// for the block time, then sleeps; under the passive policy it sleeps at
// once. Measured as the root thread's CPU time while the program sleeps
// 300 ms after a region.

// CHECK: root waited as the policy says

#include "groups.h"
#include <dirent.h>
#include <time.h>

// CPU time of the thread named omp-a, in milliseconds, or -1.
static double root_cpu_ms(void) {
  double ms = -1;
  DIR *d = opendir("/proc/self/task");
  GROUPS_CHECK(d);
  for (struct dirent *e; (e = readdir(d));) {
    if (e->d_name[0] == '.')
      continue;
    char path[128], comm[32] = "", stat[1024];
    snprintf(path, sizeof(path), "/proc/self/task/%s/comm", e->d_name);
    FILE *f = fopen(path, "r");
    if (!f)
      continue;
    if (!fgets(comm, sizeof(comm), f))
      comm[0] = 0;
    fclose(f);
    if (strcmp(comm, "omp-a\n"))
      continue;
    snprintf(path, sizeof(path), "/proc/self/task/%s/stat", e->d_name);
    f = fopen(path, "r");
    GROUPS_CHECK(f);
    size_t n = fread(stat, 1, sizeof(stat) - 1, f);
    fclose(f);
    stat[n] = 0;
    // Fields 14 and 15 (utime, stime) follow the command in parentheses.
    char *p = strrchr(stat, ')');
    GROUPS_CHECK(p);
    unsigned long utime, stime;
    GROUPS_CHECK(sscanf(p + 2,
                        "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %lu %lu",
                        &utime, &stime) == 2);
    ms = (utime + stime) * 1000.0 / sysconf(_SC_CLK_TCK);
  }
  closedir(d);
  return ms;
}

int main(int argc, char **argv) {
  groups_setup(argv);
  GROUPS_CHECK(argc == 2);
  int spin = !strcmp(argv[1], "spin");
  int d = groups_device(0), on_host = 1;
#pragma omp target device(d) map(from : on_host)
  on_host = omp_is_initial_device();
  GROUPS_CHECK(!on_host);
  double before = root_cpu_ms();
  GROUPS_CHECK(before >= 0);
  struct timespec t = {0, 300 * 1000 * 1000};
  while (nanosleep(&t, &t))
    ;
  double used = root_cpu_ms() - before;
  printf("root CPU time while idle for 300 ms: %.0f ms\n", used);
  // Spinning: most of the 300 ms, allowing for a busy machine. Sleeping:
  // at most a few clock ticks.
  GROUPS_CHECK(spin ? used >= 100 : used <= 30);
  int value = 0;
#pragma omp target device(d) map(from : value)
  value = 42;
  GROUPS_CHECK(value == 42);
  printf("root waited as the policy says\n");
  return 0;
}

// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: env KMP_BLOCKTIME=1000ms %libomptarget-run-generic spin \
// RUN:   | %fcheck-generic
// RUN: env OMP_WAIT_POLICY=passive %libomptarget-run-generic sleep \
// RUN:   | %fcheck-generic

// A group root waits for its next region as libomp's threads do: it spins
// for the block time, then sleeps; under the passive policy it sleeps at
// once. While the program sleeps 300 ms after a region, the root's scheduler
// state is sampled 20 times: a spinning root is always runnable (R), even when
// other programs share its CPUs; a sleeping root waits (S). CPU time would
// depend on the machine's load.

// CHECK: root waited as the policy says

#include "groups.h"
#include <dirent.h>
#include <time.h>

// The scheduler state of the thread named omp-a ('R', 'S', ...), or 0.
static char root_state(void) {
  char state = 0;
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
    // The state follows the command in parentheses.
    char *p = strrchr(stat, ')');
    GROUPS_CHECK(p && p[1] == ' ');
    state = p[2];
  }
  closedir(d);
  return state;
}

int main(int argc, char **argv) {
  groups_setup(argv);
  GROUPS_CHECK(argc == 2);
  int spin = !strcmp(argv[1], "spin");
  int d = groups_device(0), on_host = 1;
#pragma omp target device(d) map(from : on_host)
  on_host = omp_is_initial_device();
  GROUPS_CHECK(!on_host);
  int running = 0, waiting = 0;
  for (int i = 0; i < 20; ++i) {
    struct timespec t = {0, 15 * 1000 * 1000};
    while (nanosleep(&t, &t))
      ;
    char state = root_state();
    GROUPS_CHECK(state != 0);
    running += state == 'R';
    waiting += state == 'S';
  }
  printf("root state over 300 ms: %d of 20 running, %d waiting\n", running,
         waiting);
  fflush(stdout);
  GROUPS_CHECK(spin ? running >= 18 : waiting >= 18);
  int value = 0;
#pragma omp target device(d) map(from : value)
  value = 42;
  GROUPS_CHECK(value == 42);
  printf("root waited as the policy says\n");
  return 0;
}

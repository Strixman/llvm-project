// RUN: %libomp-compile && env OMP_PLACES=cores %libomp-run
// REQUIRES: linux
// REQUIRES: affinity
// UNSUPPORTED: gcc

// A core place holds the CPUs that Linux reports as threads of one core. The
// core numbers of Linux are not enough to tell: on some systems they restart in
// each cluster.

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

// Whether list, such as "0-1,8", contains cpu.
static int contains(const char *list, int cpu) {
  while (*list) {
    char *end;
    long first = strtol(list, &end, 10), last = first;
    if (end == list)
      break;
    if (*end == '-')
      last = strtol(end + 1, &end, 10);
    if (cpu >= first && cpu <= last)
      return 1;
    if (*end != ',')
      break;
    list = end + 1;
  }
  return 0;
}

int main(void) {
  int places = omp_get_num_places();
  for (int i = 0; i < places; ++i) {
    int n = omp_get_place_num_procs(i);
    int *cpus = (int *)malloc(n * sizeof(int));
    omp_get_place_proc_ids(i, cpus);
    char path[128], siblings[4096] = "";
    snprintf(path, sizeof(path),
             "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",
             cpus[0]);
    FILE *f = fopen(path, "r");
    if (!f || !fgets(siblings, sizeof(siblings), f)) {
      printf("no topology in sysfs\n");
      return 0;
    }
    fclose(f);
    for (int j = 1; j < n; ++j)
      if (!contains(siblings, cpus[j])) {
        printf("place %d holds CPUs %d and %d of different cores\n", i, cpus[0],
               cpus[j]);
        return 1;
      }
    free(cpus);
  }
  printf("%d places\n", places);
  return 0;
}

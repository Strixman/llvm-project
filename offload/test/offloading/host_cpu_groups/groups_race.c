// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-run-and-check-generic

// Eight threads make the first launch on one group together: exactly one
// root thread, named omp-a, is created.

// CHECK: one root

#include "groups.h"
#include <dirent.h>
#include <pthread.h>

static pthread_barrier_t start;

static void *launch(void *arg) {
  int d = groups_device(0), on = 0;
  pthread_barrier_wait(&start);
#pragma omp target device(d) map(from : on)
  on = !omp_is_initial_device();
  GROUPS_CHECK(on);
  return NULL;
}

static int roots(void) {
  int n = 0;
  DIR *dir = opendir("/proc/self/task");
  GROUPS_CHECK(dir);
  for (struct dirent *e; (e = readdir(dir));) {
    char path[300], name[32] = "";
    snprintf(path, sizeof(path), "/proc/self/task/%s/comm", e->d_name);
    FILE *f = fopen(path, "r");
    if (!f)
      continue;
    if (fgets(name, sizeof(name), f) && !strcmp(name, "omp-a\n"))
      ++n;
    fclose(f);
  }
  closedir(dir);
  return n;
}

int main(int argc, char **argv) {
  groups_setup(argv);
  pthread_t t[8];
  GROUPS_CHECK(!pthread_barrier_init(&start, NULL, 8));
  for (int i = 0; i < 8; ++i)
    GROUPS_CHECK(!pthread_create(&t[i], NULL, launch, NULL));
  for (int i = 0; i < 8; ++i)
    GROUPS_CHECK(!pthread_join(t[i], NULL));
  GROUPS_CHECK(roots() == 1);
  printf("one root\n");
  return 0;
}

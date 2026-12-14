// clang-format off
// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %clang-generic -fPIC -shared -DDSO %s -o %t.so
// RUN: %clang-generic %s -o %t -ldl
// RUN: %libomptarget-run-generic %t.so | %fcheck-generic
// clang-format on

// A shared object with its own offload image is loaded and closed 1,000 times
// while the groups are dormant, while a root is starting, while a group is
// busy with a region of the program's own image, and after launches of the
// object's kernels on both groups. Unloading an image waits only for regions
// of that image. Threads and memory mappings (thread stacks among them) reach
// a plateau between cycle 10 and cycle 1,000.

// CHECK: plateau: threads {{[0-9]+}} {{[0-9]+}}, mappings {{[0-9]+}} {{[0-9]+}}, equal

#ifdef DSO
int dso_sum(int d) {
  int s = 0;
#pragma omp target device(d) map(tofrom : s)
  for (int i = 1; i <= 100; ++i)
    s += i;
  return s;
}
#else
#include "groups.h"
#include <dirent.h>
#include <dlfcn.h>
#include <pthread.h>

static int count(const char *dirname) {
  int n = 0;
  DIR *dir = opendir(dirname);
  GROUPS_CHECK(dir);
  while (readdir(dir))
    ++n;
  closedir(dir);
  return n;
}

static int mappings(void) {
  FILE *f = fopen("/proc/self/maps", "r");
  GROUPS_CHECK(f);
  int n = 0;
  for (int c; (c = fgetc(f)) != EOF;)
    n += c == '\n';
  fclose(f);
  return n;
}

static int release, running;

static void *busy(void *arg) {
  int d = (int)(long)arg, *rel = &release, *run = &running;
#pragma omp target device(d) firstprivate(rel, run)
  {
    __atomic_store_n(run, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n(rel, __ATOMIC_ACQUIRE))
      sched_yield();
  }
  return NULL;
}

static void *first(void *arg) {
  int d = (int)(long)arg, on = 0;
#pragma omp target device(d) map(from : on)
  on = 1;
  GROUPS_CHECK(on);
  return NULL;
}

static void cycle(const char *path, int d) {
  void *h = dlopen(path, RTLD_NOW);
  GROUPS_CHECK(h);
  int (*f)(int) = (int (*)(int))dlsym(h, "dso_sum");
  GROUPS_CHECK(f);
  if (d >= 0)
    GROUPS_CHECK(f(d) == 5050);
  GROUPS_CHECK(!dlclose(h));
}

int main(int argc, char **argv) {
  groups_setup(argv);
  int a = groups_device(0), b = groups_device(groups_count - 1), i = 0;
  // Dormant: no root exists yet.
  for (; i < 5; ++i)
    cycle(argv[1], -1);
  // Starting: the object is closed while the first launch on b starts its
  // root. No target operation may overlap dlopen or dlclose: an operation
  // loads pending images under libomptarget's table lock and calls dlopen,
  // while the object's constructor or destructor, run under the loader lock,
  // takes the table lock, which deadlocks stock runtimes too (hazard O45). So
  // this thread loads every pending image itself before the launch starts.
  void *h = dlopen(argv[1], RTLD_NOW);
  GROUPS_CHECK(h);
  for (int g = 0; g < 2; ++g)
    omp_target_free(omp_target_alloc(1, g ? b : a), g ? b : a);
  pthread_t t;
  GROUPS_CHECK(!pthread_create(&t, NULL, first, (void *)(long)b));
  GROUPS_CHECK(!dlclose(h));
  GROUPS_CHECK(!pthread_join(t, NULL));
  ++i;
  // Busy: a holds a region of the program's image while the object's
  // kernels run on b and the object is closed.
  if (a != b) {
    GROUPS_CHECK(!pthread_create(&t, NULL, busy, (void *)(long)a));
    while (!__atomic_load_n(&running, __ATOMIC_ACQUIRE))
      sched_yield();
    for (; i < 10; ++i)
      cycle(argv[1], b);
    __atomic_store_n(&release, 1, __ATOMIC_RELEASE);
    GROUPS_CHECK(!pthread_join(t, NULL));
  }
  for (; i < 10; ++i)
    cycle(argv[1], i % 2 ? a : b);
  int threads10 = count("/proc/self/task"), maps10 = mappings();
  for (; i < 1000; ++i)
    cycle(argv[1], i % 2 ? a : b);
  int threads1000 = count("/proc/self/task"), maps1000 = mappings();
  printf("plateau: threads %d %d, mappings %d %d, %s\n", threads10, threads1000,
         maps10, maps1000,
         threads10 == threads1000 && maps10 == maps1000 ? "equal" : "growing");
  return 0;
}
#endif

// RUN: %libomp-compile -D_GNU_SOURCE && env KMP_BLOCKTIME=0 %libomp-run
// RUN: %libomp-run
// REQUIRES: linux, affinity, multicpu

// A device root that exits leaves its workers in the pool; a later root with
// the same CPUs reuses its domain and those workers, so creating and retiring
// device roots does not add threads. A hard pause is refused while a device
// root lives, and works once it has exited.

#include "cpu_domain.h"
#include <dirent.h>
#include <errno.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

static int domain_cpu;
static int root_tid;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cond = PTHREAD_COND_INITIALIZER;
static int entered, may_exit;

static int live_threads(void) {
  DIR *d = opendir("/proc/self/task");
  if (!d)
    abort();
  int n = 0;
  struct dirent *e;
  while ((e = readdir(d)))
    n += e->d_name[0] != '.';
  closedir(d);
  return n;
}

static void region(void *arg) {
  int device = *(int *)arg, n = 0;
#pragma omp parallel num_threads(3) reduction(+ : n)
  n += cpu_domain_device_num() == device && sched_getcpu() == domain_cpu;
  CHECK(n == 3, "team outside the domain or with a wrong device number");
}

static void *short_root(void *arg) {
  root_tid = syscall(SYS_gettid);
  CHECK(cpu_domain_enter(*(int *)arg, &domain_cpu, 1, NULL) == 0,
        "enter failed");
  CHECK(cpu_domain_run(region, arg) == 0, "run failed");
  return 0;
}

static void *waiting_root(void *arg) {
  CHECK(cpu_domain_enter(*(int *)arg, &domain_cpu, 1, NULL) == 0,
        "enter failed");
  CHECK(cpu_domain_run(region, arg) == 0, "run failed");
  pthread_mutex_lock(&lock);
  entered = 1;
  pthread_cond_broadcast(&cond);
  while (!may_exit)
    pthread_cond_wait(&cond, &lock);
  pthread_mutex_unlock(&lock);
  return 0;
}

static void cycle(int device) {
  pthread_t t;
  if (pthread_create(&t, 0, short_root, &device) != 0)
    abort();
  if (pthread_join(t, 0))
    abort();
  // The join can finish before Linux removes the task from procfs. Wait
  // for this root specifically so a leaked worker still changes the count.
  char path[64];
  snprintf(path, sizeof(path), "/proc/self/task/%d", root_tid);
  while (access(path, F_OK) == 0)
    sched_yield();
  if (errno != ENOENT)
    abort();
}

int main(void) {
  domain_cpu = last_cpu();
  if (cpu_domain_prepare() != 0)
    abort();
  cycle(1);
  int after_first = live_threads();
  for (int i = 0; i < 50; ++i)
    cycle(1 + i % 3); // device numbers change; the CPUs do not
  int after_many = live_threads();
  if (after_many != after_first)
    fprintf(stderr, "threads: %d after one root, %d after 51\n", after_first,
            after_many);
  CHECK(after_many == after_first, "retired device roots left threads");

  int device = 4;
  pthread_t t;
  if (pthread_create(&t, 0, waiting_root, &device) != 0)
    abort();
  pthread_mutex_lock(&lock);
  while (!entered)
    pthread_cond_wait(&cond, &lock);
  pthread_mutex_unlock(&lock);
  CHECK(omp_pause_resource_all(omp_pause_hard) != 0,
        "hard pause accepted while a device root lives");
  pthread_mutex_lock(&lock);
  may_exit = 1;
  pthread_cond_broadcast(&cond);
  pthread_mutex_unlock(&lock);
  pthread_join(t, 0);
  CHECK(omp_pause_resource_all(omp_pause_hard) == 0,
        "hard pause refused after the device root exited");
  CHECK(cpu_domain_prepare() == 0, "prepare after a hard pause failed");
  cycle(5);
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

// RUN: %libomp-compile -D_GNU_SOURCE && %libomp-run
// RUN: env LIBOMP_USE_HIDDEN_HELPER_TASK=0 %libomp-run nohelpers
// REQUIRES: linux, affinity, multicpu

// Hidden helper threads inherit their creator's CPU mask, so a domain thread
// never creates them, and a hidden helper task (target nowait) created on a
// domain thread runs as a regular task on the domain's threads, before and
// after the helpers exist. cpu_domain_prepare() starts no thread and leaves
// the default wait time alone; the first hidden helper task of a host
// thread starts the helpers.

#include "cpu_domain.h"
#include <dirent.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>
#if defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#endif

typedef int (*entry_t)(int, void *);
void *__kmpc_omp_target_task_alloc(void *, int, int, size_t, size_t, entry_t,
                                   int64_t);
int __kmpc_omp_task(void *, int, void *);
int __kmpc_omp_taskwait(void *, int);
int __kmpc_global_thread_num(void *);

static int domain_cpu, helpers = 1;
static volatile int ran_on;
static pthread_barrier_t step;

// Match KMP_DEFAULT_BLOCKTIME (0 on hybrid x86 CPUs) independently of the
// table under test.
static int default_wait_us(void) {
#if defined(__i386__) || defined(__x86_64__)
  unsigned a, b, c, d;
  if (__get_cpuid_max(0, NULL) > 7 && __get_cpuid_count(7, 0, &a, &b, &c, &d) &&
      (d & (1u << 15)))
    return 0;
#endif
  return 200000;
}

// Threads of this process.
static int threads(void) {
  int n = 0;
  DIR *d = opendir("/proc/self/task");
  CHECK(d != NULL, "cannot list threads");
  if (!d)
    return -1;
  for (struct dirent *e; (e = readdir(d));)
    n += e->d_name[0] != '.';
  closedir(d);
  return n;
}

static int body(int gtid, void *task) {
  ran_on = gtid;
  return 0;
}

// Run one hidden helper task (as for target nowait) and return the gtid of
// the thread that ran it.
static int hidden_task(void) {
  int gtid = __kmpc_global_thread_num(NULL);
  void *t = __kmpc_omp_target_task_alloc(NULL, gtid, 1, 64, 0, body, -1);
  ran_on = -1;
  __kmpc_omp_task(NULL, gtid, t);
  __kmpc_omp_taskwait(NULL, gtid);
  return ran_on;
}

static void *device_root(void *arg) {
  // No prepare call yet: entering still works.
  CHECK(cpu_domain_enter(1, &domain_cpu, 1, NULL) == 0, "enter failed");
  int self = __kmpc_global_thread_num(NULL);
  CHECK(hidden_task() == self, "domain thread started hidden helpers");
  CHECK(cpu_domain_prepare() == 3, "prepare accepted on domain thread");
  pthread_barrier_wait(&step); // main prepares
  pthread_barrier_wait(&step);
  CHECK(hidden_task() == self, "domain task left the domain");
  return arg;
}

int main(int argc, char **argv) {
  pthread_t t;
  helpers = !(argc > 1 && strcmp(argv[1], "nohelpers") == 0);
  domain_cpu = last_cpu();
  pthread_barrier_init(&step, 0, 2);
  pthread_create(&t, 0, device_root, 0);
  pthread_barrier_wait(&step);
  int before = threads();
  CHECK(cpu_domain_prepare() == 0, "prepare failed");
  CHECK(threads() == before, "prepare started threads");
  // Two threads (main, the domain root) on at least two CPUs: the default
  // wait must not have turned passive.
  if (!getenv("KMP_BLOCKTIME") && !getenv("OMP_WAIT_POLICY"))
    CHECK(DOMAIN_API->wait_time_us() == default_wait_us(),
          "prepare zeroed the wait");
  int self = __kmpc_global_thread_num(NULL);
  int g = hidden_task();
  CHECK(helpers ? g != self : g == self, "host hidden task on wrong thread");
  pthread_barrier_wait(&step);
  pthread_join(t, 0);
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

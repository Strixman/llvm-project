// RUN: %libomp-compile -D_GNU_SOURCE && %libomp-run
// RUN: env LIBOMP_USE_HIDDEN_HELPER_TASK=0 %libomp-run nohelpers
// REQUIRES: linux, affinity, multicpu

// Hidden helper threads inherit their creator's CPU mask, so a domain thread
// never creates them, and a hidden helper task (target nowait) created on a
// domain thread runs as a regular task on the domain's threads, before and
// after the helpers exist. A host thread starts them with
// cpu_domain_prepare().

#include "cpu_domain.h"
#include <pthread.h>
#include <stdint.h>
#include <string.h>

typedef int (*entry_t)(int, void *);
void *__kmpc_omp_target_task_alloc(void *, int, int, size_t, size_t, entry_t,
                                   int64_t);
int __kmpc_omp_task(void *, int, void *);
int __kmpc_omp_taskwait(void *, int);
int __kmpc_global_thread_num(void *);

static int domain_cpu, helpers = 1;
static volatile int ran_on;
static pthread_barrier_t step;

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
  CHECK(cpu_domain_prepare() == 0, "prepare failed");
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

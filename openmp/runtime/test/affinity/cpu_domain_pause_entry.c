// RUN: %libomp-compile -D_GNU_SOURCE && %libomp-run
// REQUIRES: linux, affinity, ompt

// A hard pause must not succeed while a thread is inside the domain entry.
// The tool's thread-begin callback holds a root inside its registration,
// after the entry started; the host's pause must be refused, and the entry
// must then finish and run a region.

#include "cpu_domain.h"
#include <omp-tools.h>
#include <pthread.h>
#include <unistd.h>

static pthread_barrier_t step;
static _Thread_local int hold_here;
static int cpu, ran;

static void on_thread_begin(ompt_thread_t type, ompt_data_t *data) {
  if (hold_here) {
    hold_here = 0;
    pthread_barrier_wait(&step); // the host tries to pause now
    pthread_barrier_wait(&step);
  }
}
static int init(ompt_function_lookup_t lookup, int dev, ompt_data_t *data) {
  ompt_set_callback_t set = (ompt_set_callback_t)lookup("ompt_set_callback");
  set(ompt_callback_thread_begin, (ompt_callback_t)on_thread_begin);
  return 1;
}
static void fini(ompt_data_t *data) {}
ompt_start_tool_result_t *ompt_start_tool(unsigned int version,
                                          const char *runtime) {
  static ompt_start_tool_result_t result = {init, fini, {0}};
  return &result;
}

static void region(void *unused) {
#pragma omp parallel num_threads(2)
#pragma omp atomic
  ++ran;
}
static void *root(void *unused) {
  hold_here = 1;
  CHECK(cpu_domain_enter(7, &cpu, 1, NULL) == 0, "entry failed");
  CHECK(cpu_domain_run(region, NULL) == 0, "region failed");
  return NULL;
}

int main(void) {
  alarm(60); // a pause that waits for the held root would hang
  cpu = last_cpu();
  pthread_t t;
  if (cpu_domain_prepare() || pthread_barrier_init(&step, NULL, 2) ||
      pthread_create(&t, NULL, root, NULL))
    abort();
  pthread_barrier_wait(&step);
  CHECK(omp_pause_resource_all(omp_pause_hard) != 0,
        "hard pause succeeded during entry");
  pthread_barrier_wait(&step);
  if (pthread_join(t, NULL))
    abort();
  CHECK(ran == 2, "region did not run on two threads");
  // With the root gone, the pause succeeds.
  CHECK(omp_pause_resource_all(omp_pause_hard) == 0, "hard pause refused");
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

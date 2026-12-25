// REQUIRES: ompt
// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic

// RUN: env EXIT_FROM_CALLBACK=1 %libomptarget-run-generic 2>&1 | %fcheck-generic --check-prefix=EXIT
// EXIT: target end started

// The plugin has already returned from launch at the target-end callback.
// The launching thread still owns the queue and must finish using it before
// the runtime deinitializes the device.

// CHECK: target end started
// CHECK-NOT: device finalized early
// CHECK: target end finished
// CHECK: device finalized after target end
// CHECK-NOT: Failed to query queue

#include "groups.h"
#include <omp-tools.h>
#include <pthread.h>

static int at_end, exiting, done;

static void target(ompt_target_t kind, ompt_scope_endpoint_t endpoint, int d,
                   ompt_data_t *task, ompt_id_t id, const void *code) {
  if (endpoint != ompt_scope_end)
    return;
  fprintf(stderr, "target end started\n");
  if (getenv("EXIT_FROM_CALLBACK"))
    exit(0);
  __atomic_store_n(&at_end, 1, __ATOMIC_RELEASE);
  while (!__atomic_load_n(&exiting, __ATOMIC_ACQUIRE))
    sched_yield();
  usleep(200000);
  fprintf(stderr, "target end finished\n");
  __atomic_store_n(&done, 1, __ATOMIC_RELEASE);
}

static void finish(int d) {
  if (!getenv("EXIT_FROM_CALLBACK") &&
      !__atomic_load_n(&done, __ATOMIC_ACQUIRE)) {
    fprintf(stderr, "device finalized early\n");
    _exit(2);
  }
  fprintf(stderr, "device finalized after target end\n");
}

static int init(ompt_function_lookup_t lookup, int device, ompt_data_t *data) {
  ompt_set_callback_t set = (ompt_set_callback_t)lookup("ompt_set_callback");
  return set &&
         set(ompt_callback_target, (ompt_callback_t)target) != ompt_set_never &&
         set(ompt_callback_device_finalize, (ompt_callback_t)finish) !=
             ompt_set_never;
}

ompt_start_tool_result_t *ompt_start_tool(unsigned int version,
                                          const char *runtime) {
  static ompt_start_tool_result_t tool = {init, NULL, {0}};
  return &tool;
}

static void *launch(void *arg) {
  int d = groups_device(0), offloaded = 0;
#pragma omp target device(d) map(from : offloaded)
  offloaded = !omp_is_initial_device();
  GROUPS_CHECK(offloaded);
  return NULL;
}

static void release(void) { __atomic_store_n(&exiting, 1, __ATOMIC_RELEASE); }

int main(int argc, char **argv) {
  groups_setup(argv);
  pthread_t t;
  GROUPS_CHECK(!atexit(release));
  GROUPS_CHECK(!pthread_create(&t, NULL, launch, NULL));
  GROUPS_CHECK(!pthread_detach(t));
  while (!__atomic_load_n(&at_end, __ATOMIC_ACQUIRE))
    sched_yield();
  return 0;
}

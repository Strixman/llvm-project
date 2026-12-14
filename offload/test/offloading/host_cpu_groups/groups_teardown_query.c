// REQUIRES: ompt
// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-run-and-check-generic
// CHECK: queried device count during finalization

#include <omp-tools.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

// Device finalization is synchronous. If the device lock is still held,
// querying the device count from this callback deadlocks.
static void finish(int device) {
  if (omp_get_num_devices() <= device)
    abort();
  puts("queried device count during finalization");
  fflush(stdout);
}

static int init(ompt_function_lookup_t lookup, int device, ompt_data_t *data) {
  ompt_set_callback_t set = (ompt_set_callback_t)lookup("ompt_set_callback");
  return set && set(ompt_callback_device_finalize, (ompt_callback_t)finish) !=
                    ompt_set_never;
}

ompt_start_tool_result_t *ompt_start_tool(unsigned int version,
                                          const char *runtime) {
  static ompt_start_tool_result_t tool = {init, NULL, {0}};
  return &tool;
}

int main(void) {
  int host = 1;
#pragma omp target map(from : host)
  host = omp_is_initial_device();
  return host;
}

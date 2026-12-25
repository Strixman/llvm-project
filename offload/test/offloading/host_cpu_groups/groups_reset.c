// REQUIRES: host || riscv64-unknown-linux-gnu
// REQUIRES: host-at-least-2-cpus
// RUN: %libomptarget-compile-run-and-check-generic

// Every region on a group starts from the device's initial state: a region
// that changes thread counts, dynamic adjustment, schedule, default device
// and default allocator leaves none of it to the next one.

// CHECK: reset 0
// CHECK: reset 1

#include "groups.h"

struct icvs {
  int threads, dynamic, kind, chunk, device;
  omp_allocator_handle_t allocator;
};

static struct icvs read_icvs(void) {
  struct icvs v;
  omp_sched_t kind;
  v.threads = omp_get_max_threads();
  v.dynamic = omp_get_dynamic();
  omp_get_schedule(&kind, &v.chunk);
  v.kind = kind;
  v.device = omp_get_default_device();
  v.allocator = omp_get_default_allocator();
  return v;
}

int main(int argc, char **argv) {
  groups_setup(argv);
  GROUPS_CHECK(groups_count == 2);
  for (int g = 0; g < groups_count; ++g) {
    int d = groups_device(g);
    struct icvs first, second;
#pragma omp target device(d) map(from : first)
    {
      first = read_icvs();
      omp_set_num_threads(first.threads + 3);
      omp_set_dynamic(!first.dynamic);
      omp_set_schedule(omp_sched_static, 7);
      omp_set_default_device(first.device + 1);
      omp_set_default_allocator(omp_high_bw_mem_alloc);
    }
#pragma omp target device(d) map(from : second)
    second = read_icvs();
    GROUPS_CHECK(first.threads == second.threads &&
                 first.dynamic == second.dynamic && first.kind == second.kind &&
                 first.chunk == second.chunk && first.device == second.device &&
                 first.allocator == second.allocator);
    printf("reset %d\n", g);
  }
  return 0;
}

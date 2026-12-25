// RUN: %libomptarget-compile-run-and-check-generic

// omp_free of memory that a custom allocator got through its default-memory
// fallback. libomp read the predefined allocator's handle as a pointer when
// the offload runtime was present.

#include <omp.h>
#include <stdio.h>

int main(void) {
  omp_alloctrait_t t[2] = {{omp_atk_pool_size, 100},
                           {omp_atk_fallback, omp_atv_default_mem_fb}};
  omp_allocator_handle_t a = omp_init_allocator(omp_default_mem_space, 2, t);
  char *p = omp_alloc(1000, a);
  p[999] = 1;
  omp_free(p, a);
  omp_destroy_allocator(a);
  // CHECK: PASS
  puts("PASS");
  return 0;
}

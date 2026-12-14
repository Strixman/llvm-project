// RUN: %libomp-compile -D_GNU_SOURCE && env OMP_WAIT_POLICY=passive %libomp-run
// REQUIRES: linux, affinity

// Workers can still be entering a blocking wait when the helper team is
// reaped. Repeatedly tear it down immediately after initialization.
#include "cpu_domain.h"

int main(void) {
  for (int i = 0; i < 50; ++i) {
    if (cpu_domain_prepare() || omp_pause_resource_all(omp_pause_hard))
      return EXIT_FAILURE;
  }
  printf("passed\n");
  return EXIT_SUCCESS;
}

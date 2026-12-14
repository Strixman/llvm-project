// RUN: %libomp-compile -D_GNU_SOURCE && env OMP_WAIT_POLICY=passive %libomp-run
// REQUIRES: linux, affinity

// Workers can still be entering a blocking wait when the helper team is
// reaped. Repeatedly tear it down immediately after initialization.
// cpu_domain_prepare() does not start the hidden helpers; one hidden helper
// task (as for target nowait) does.
#include "cpu_domain.h"
#include <stdint.h>

typedef int (*entry_t)(int, void *);
void *__kmpc_omp_target_task_alloc(void *, int, int, size_t, size_t, entry_t,
                                   int64_t);
int __kmpc_omp_task(void *, int, void *);
int __kmpc_omp_taskwait(void *, int);
int __kmpc_global_thread_num(void *);

static int body(int gtid, void *task) { return 0; }

int main(void) {
  for (int i = 0; i < 50; ++i) {
    if (cpu_domain_prepare())
      return EXIT_FAILURE;
    int gtid = __kmpc_global_thread_num(NULL);
    __kmpc_omp_task(
        NULL, gtid,
        __kmpc_omp_target_task_alloc(NULL, gtid, 1, 64, 0, body, -1));
    __kmpc_omp_taskwait(NULL, gtid);
    if (omp_pause_resource_all(omp_pause_hard))
      return EXIT_FAILURE;
  }
  printf("passed\n");
  return EXIT_SUCCESS;
}

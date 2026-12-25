// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %clang %flags %flags_clang %s -o %t -lomptarget -lomp
// RUN: %libomptarget-run-generic

// Deliberately link without a device image. Control the last reference here
// rather than keeping an implicit registration until process exit.
#include <omp.h>
#include <stddef.h>

extern void __tgt_rtl_init(void);
extern void __tgt_rtl_deinit(void);

int main(void) {
  for (int i = 0; i < 2; ++i) {
    __tgt_rtl_init();
    if (!omp_get_uid_from_device(omp_get_initial_device()))
      return 1;
    __tgt_rtl_deinit();
    if (omp_get_num_devices() != 0 || omp_target_alloc(1, 0) != NULL)
      return 2;
  }
  return 0;
}

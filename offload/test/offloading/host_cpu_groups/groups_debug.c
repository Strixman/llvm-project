// clang-format off
// REQUIRES: libomptarget-debug
// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: env LIBOMPTARGET_DEBUG=1 %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic %if riscv64-unknown-linux-gnu %{ --check-prefixes=CHECK,RISCV %}
// clang-format on

// LIBOMPTARGET_DEBUG reports each group's CPUs, platform and admitted CPUs,
// and its root's start, device number, stack size, wait time and stop.

// RISCV: RISC-V machine-wide properties accepted without hwprobe: za64rs, zic64b, ziccamoa, ziccif, zicclsm, ziccrse, zicbop
// CHECK: CPU group 'a': plugin device 0, CPUs {{[0-9,]+}}, admitted by platform generic: none
// CHECK: CPU group 'a': starting the root of device [[DEV:[0-9]+]], stack {{[0-9]+}} bytes, wait time {{-?[0-9]+}} us
// CHECK: CPU group 'a': root runs on CPUs {{[0-9,]+}} as device [[DEV]]
// CHECK: ran on [[DEV]]
// CHECK: CPU group 'a': root stopped and joined

#include "groups.h"

int main(int argc, char **argv) {
  groups_setup(argv);
  int d = groups_device(0), num = -1;
#pragma omp target device(d) map(from : num)
  num = omp_get_device_num();
  printf("ran on %d\n", num);
  fflush(stdout);
  return 0;
}

// clang-format off
// REQUIRES: host || riscv64-unknown-linux-gnu
//
// A bitcode image, which the plugin would compile and load, is refused for
// groups.
// RUN: %clang-generic -fopenmp-target-jit -fuse-ld=lld \
// RUN:   -Wl,--device-compiler=-fuse-ld=lld %s -o %t.jit
// RUN: env OMP_TARGET_OFFLOAD=MANDATORY %not --crash %t.jit group 2>&1 \
// RUN:   | %fcheck-generic --check-prefix=BITCODE
//
// On RISC-V an image needing an extension the CPUs lack (no K3 CPU has Zbkb),
// or a longer minimum vector length than the group is known to have, is
// refused before it is loaded: its constructor never runs. Under the default
// policy no device has an image, so the region runs on the host; under
// mandatory the program stops. Without groups the stock devices load the
// image, so the constructor does run (the positive control).
// RUN: %if riscv64-unknown-linux-gnu %{ %clang-generic \
// RUN:   -Xopenmp-target=riscv64-unknown-linux-gnu -march=rv64gcv_zbkb \
// RUN:   %s -o %t.zbkb %}
// RUN: %if riscv64-unknown-linux-gnu %{ env OMP_TARGET_OFFLOAD=MANDATORY \
// RUN:   %not --crash %t.zbkb group 2>&1 \
// RUN:   | %fcheck-generic --check-prefixes=REFUSED,ZBKB %}
// RUN: %if riscv64-unknown-linux-gnu %{ %t.zbkb group 2>&1 \
// RUN:   | %fcheck-generic --check-prefixes=REFUSED,ZBKB,HOST %}
// RUN: %if riscv64-unknown-linux-gnu %{ %t.zbkb 2>&1 \
// RUN:   | %fcheck-generic --check-prefix=LOADED %}
// RUN: %if riscv64-unknown-linux-gnu %{ %clang-generic \
// RUN:   -Xopenmp-target=riscv64-unknown-linux-gnu -march=rv64gcv_zvl1024b \
// RUN:   %s -o %t.zvl %}
// RUN: %if riscv64-unknown-linux-gnu %{ env OMP_TARGET_OFFLOAD=MANDATORY \
// RUN:   %not --crash %t.zvl group 2>&1 \
// RUN:   | %fcheck-generic --check-prefixes=REFUSED,ZVL %}
// clang-format on

// BITCODE: CPU group 'g' accepts only ELF images; a bitcode image is refused

// REFUSED-NOT: image constructor ran
// ZBKB: image needs zbkb, which CPUs of group 'g' lack
// ZVL: image needs zvl1024b, which CPUs of group 'g' lack
// HOST: offloaded 0
// REFUSED-NOT: image constructor ran

// LOADED: image constructor ran
// LOADED: offloaded 1

#define _GNU_SOURCE
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Only the device compilations, which name the extra extension, get the
// constructor; it reports when the image is loaded.
#if defined(__riscv_zbkb) ||                                                   \
    (defined(__riscv_v_min_vlen) && __riscv_v_min_vlen >= 1024)
#pragma omp declare target
__attribute__((constructor)) static void image_ctor(void) {
  static const char Msg[] = "image constructor ran\n";
  if (write(2, Msg, sizeof(Msg) - 1) < 0)
    _exit(3);
}
#pragma omp end declare target
#endif

int main(int argc, char **argv) {
  if (argc > 1 && !strcmp(argv[1], "group")) {
    // One group made of the first CPU this process may use.
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set))
      return 1;
    int cpu = 0;
    while (cpu < CPU_SETSIZE && !CPU_ISSET(cpu, &set))
      ++cpu;
    char value[32];
    snprintf(value, sizeof(value), "g:%d", cpu);
    if (setenv("LIBOMPTARGET_HOST_CPU_GROUPS", value, 1))
      return 1;
    char *args[] = {argv[0], "run", NULL};
    execv("/proc/self/exe", args);
    return 1;
  }
  int on_host = 1;
#pragma omp target map(from : on_host)
  on_host = omp_is_initial_device();
  printf("offloaded %d\n", !on_host);
  return 0;
}

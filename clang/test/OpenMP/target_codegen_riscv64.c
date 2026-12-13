// RUN: %clang_cc1 -verify -fopenmp -triple riscv64-unknown-linux-gnu -fopenmp-targets=riscv64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=HOST
// RUN: %clang_cc1 -verify -fopenmp -triple riscv64-unknown-linux-gnu -fopenmp-targets=riscv64-unknown-linux-gnu -emit-llvm-bc %s -o %t.bc
// RUN: %clang_cc1 -verify -fopenmp -triple riscv64-unknown-linux-gnu -fopenmp-is-target-device -fopenmp-host-ir-file-path %t.bc -emit-llvm %s -o - | FileCheck %s --check-prefix=DEVICE
// expected-no-diagnostics

// HOST: @.offloading.entry.__omp_offloading_{{.*}}_run_l{{[0-9]+}} = weak constant %struct.__tgt_offload_entry
// HOST: call i32 @__tgt_target_kernel(
// DEVICE: define {{.*}}void @__omp_offloading_{{.*}}_run_l{{[0-9]+}}(
void run(int *p) {
#pragma omp target map(tofrom : p[0])
  *p += 1;
}

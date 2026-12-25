// RUN: %clang_cc1 -verify -fopenmp -triple riscv64-unknown-linux-gnu -fopenmp-targets=riscv64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,HOST
// RUN: %clang_cc1 -verify -fopenmp -triple riscv64-unknown-linux-gnu -fopenmp-targets=riscv64-unknown-linux-gnu -emit-llvm-bc %s -o %t.bc
// RUN: %clang_cc1 -verify -fopenmp -triple riscv64-unknown-linux-gnu -fopenmp-is-target-device -fopenmp-host-ir-file-path %t.bc -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,DEVICE
// expected-no-diagnostics

#pragma omp declare target
void cpu(void);
void arch(void);
void target_cpu(void);
void nohost(void);
#pragma omp declare variant(cpu) match(device = {kind(cpu)})
void f(void);
#pragma omp declare variant(arch) match(device = {arch(riscv64)})
void g(void);
#pragma omp declare variant(target_cpu) match(target_device = {kind(cpu), arch(riscv64)})
void h(void);
#pragma omp declare variant(nohost) match(device = {kind(nohost)})
void fallback(void);
#pragma omp end declare target

void run(void) {
#pragma omp target
  {
    // CHECK: call void @cpu()
    // CHECK: call void @arch()
    // CHECK: call void @target_cpu()
    // HOST: call void @fallback()
    // DEVICE: call void @nohost()
    f();
    g();
    h();
    fallback();
  }
}

// REQUIRES: riscv-registered-target
// DEFINE: %{triple} = riscv64-unknown-linux-gnu
// DEFINE: %{target} = -Xopenmp-target=%{triple}
// DEFINE: %{offload} = %clang --target=%{triple} -fopenmp -fopenmp-targets=%{triple} -march=rv64gc %{target} -march=rv64gcv
// DEFINE: %{trace} = %{offload} -### %s
// DEFINE: %{check} = FileCheck %s --implicit-check-not=error:
// RUN: %{trace} 2>&1 | %{check} -DABI=lp64d
// RUN: %{trace} -mabi=lp64d 2>&1 | %{check} -DABI=lp64d
// RUN: %{trace} %{target} -mabi=lp64d 2>&1 | %{check} -DABI=lp64d
// RUN: %{trace} %{target} -mabi=lp64f 2>&1 | %{check} -DABI=lp64f
// RUN: %{trace} %{target} -mabi=lp64 2>&1 | %{check} -DABI=lp64
// RUN: %{trace} %{target} -mabi=lp64d -foffload-lto 2>&1 | %{check} -DABI=lp64d --check-prefixes=CHECK,LTO
// RUN: %{offload} -c %s -o %t.o
// RUN: not %clang --target=riscv32-unknown-linux-gnu -fopenmp -fopenmp-targets=riscv32-unknown-linux-gnu -c %s -o %t.32.o 2>&1 | FileCheck %s --check-prefix=RV32

// RV32: error: OpenMP target is invalid: 'riscv32-unknown-linux-gnu'
// CHECK: "-cc1" "-triple" "riscv64-unknown-linux-gnu"
// CHECK-SAME: "-target-feature" "-v"
// CHECK-SAME: "-target-abi" "lp64d"
// CHECK: "-cc1" "-triple" "riscv64-unknown-linux-gnu"
// LTO-SAME: "-flto=full"
// CHECK-SAME: "-target-feature" "+v"
// CHECK-SAME: "-target-abi" "[[ABI]]"
// CHECK-SAME: "-fopenmp-is-target-device"
// CHECK: "--host-triple=riscv64-unknown-linux-gnu" "--host-march=rv64gc" "--host-abi=lp64d"

void run(void) {
#pragma omp target
  {}
}

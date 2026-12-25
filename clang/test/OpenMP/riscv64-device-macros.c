// The auxiliary host triple must not contribute a second floating-point ABI.
// DEFINE: %{triple} = riscv64-unknown-linux-gnu
// DEFINE: %{device} = %clang_cc1 -triple %{triple} -aux-triple %{triple} -fopenmp -fopenmp-is-target-device -target-feature +f -target-feature +d -E -dM %s
// DEFINE: %{check} = FileCheck %s --implicit-check-not=__riscv_float_abi_
// RUN: %{device} -target-abi lp64d | %{check} -DABI=double
// RUN: %{device} -target-abi lp64f | %{check} -DABI=single
// RUN: %{device} -target-abi lp64 | %{check} -DABI=soft

// CHECK: #define __riscv_float_abi_[[ABI]] 1

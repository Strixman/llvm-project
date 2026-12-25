// REQUIRES: riscv-registered-target
// UNSUPPORTED: system-windows

// RUN: %clang --target=riscv64-unknown-linux-gnu -c %s -o %t.dev.o
// RUN: llvm-offload-binary -o %t.out --image=file=%t.dev.o,kind=openmp,triple=riscv64-unknown-linux-gnu
// RUN: %clang --target=riscv64-unknown-linux-gnu -c %s -o %t.o -Xclang -fembed-offload-object=%t.out
// RUN: clang-linker-wrapper --host-triple=riscv64-unknown-linux-gnu --triple=riscv64-unknown-linux-gnu --dry-run --linker-path=/usr/bin/ld %t.o -o a.out 2>&1 | FileCheck %s
// CHECK: clang{{.*}} -o {{.*}}.img {{.*}}--target=riscv64-unknown-linux-gnu {{.*}}.o

int x;

// REQUIRES: riscv-registered-target, lld
// UNSUPPORTED: system-windows

// Link without a sysroot so that different host and device ABIs can be
// checked without requiring a multilib installation.
// DEFINE: %{triple} = riscv64-unknown-linux-gnu
// DEFINE: %{link} = env -u CLANG_NO_DEFAULT_CONFIG %clang --no-default-config --target=%{triple} -fopenmp -fopenmp-targets=%{triple} -march=rv64gc -Xopenmp-target=%{triple} -march=rv64gcv -nostdlib -shared -fuse-ld=lld -Wl,--device-compiler=-nostdlib,--device-compiler=-fuse-ld=lld -save-temps %s
// RUN: mkdir -p %t.dir
// RUN: cd %t.dir
// RUN: %{link} -Xopenmp-target=%{triple} -mabi=lp64f -o native.so
// RUN: llvm-readelf -h native.so.openmp.image.wrapper.o | FileCheck %s --check-prefix=DOUBLE
// RUN: llvm-readelf -h native.so.riscv64.rv64gcv.img | FileCheck %s --check-prefix=SINGLE
// RUN: %{link} -mabi=lp64f -Xopenmp-target=%{triple} -mabi=lp64d -o single.so
// RUN: llvm-readelf -h single.so.openmp.image.wrapper.o | FileCheck %s --check-prefix=SINGLE
// RUN: %{link} -v -mabi=lp64f -Xopenmp-target=%{triple} -mabi=lp64d -o verbose.so
// RUN: llvm-readelf -h verbose.so.openmp.image.wrapper.o | FileCheck %s --check-prefix=SINGLE

// RUN: %{link} -foffload-lto -mabi=lp64 -Xopenmp-target=%{triple} -mabi=lp64d -o lto.so
// RUN: llvm-readelf -h lto.so.openmp.image.wrapper.o | FileCheck %s --check-prefix=SOFT
// RUN: llvm-readelf -h lto.so.riscv64.rv64gcv.img | FileCheck %s --check-prefix=DOUBLE

// SOFT: Flags: 0x1, RVC{{$}}
// DOUBLE: Flags: {{.*}}double-float ABI
// SINGLE: Flags: {{.*}}single-float ABI

void run(void) {
#pragma omp target
  {}
}

// RUN: %libomptarget-compilexx-generic -DLIBRARY=1 -fPIC -shared -o %t.1.so
// RUN: %libomptarget-compilexx-generic -DLIBRARY=2 -fPIC -shared -o %t.2.so
// RUN: %libomptarget-compilexx-generic -DLIBRARY=3 -fPIC -shared -o %t.3.so
// RUN: %libomptarget-compilexx-generic
// RUN: %libomptarget-run-generic %t.1.so %t.2.so %t.3.so | %fcheck-generic
// REQUIRES: host || riscv64-unknown-linux-gnu

// Threads load and unload libraries with target regions at the same time. The
// first region after a library was loaded loads its image, and the host plugin
// takes the lock of the dynamic loader for that. Another thread that loads or
// unloads a library holds this lock while it registers its image. Neither may
// wait for the other.

#ifdef LIBRARY

extern int Global;
#pragma omp declare target
int Global = LIBRARY;
#pragma omp end declare target

extern "C" int run(int X) {
  int Y = 0;
#pragma omp target map(from : Y)
  Y = X + Global;
  return Y - LIBRARY;
}

#else

#include <atomic>
#include <cstdio>
#include <dlfcn.h>
#include <thread>
#include <unistd.h>

static std::atomic<int> Errors{0};

static void work(const char *Path, bool Use) {
  for (int I = 0; I < 100; ++I) {
    void *Library = dlopen(Path, RTLD_NOW | RTLD_LOCAL);
    if (!Library) {
      ++Errors;
      return;
    }
    if (Use) {
      auto Run = reinterpret_cast<int (*)(int)>(dlsym(Library, "run"));
      if (!Run || Run(I) != I)
        ++Errors;
    }
    if (dlclose(Library))
      ++Errors;
  }
}

int main(int argc, char **argv) {
  if (argc != 4)
    return 1;
  // The default action ends a deadlock.
  alarm(120);
  int Ready = 0;
#pragma omp target map(from : Ready)
  Ready = 1;
  std::thread First(work, argv[1], true), Second(work, argv[2], true),
      Unused(work, argv[3], false);
  First.join();
  Second.join();
  Unused.join();
  // CHECK: ready 1, errors 0
  printf("ready %d, errors %d\n", Ready, Errors.load());
}

#endif

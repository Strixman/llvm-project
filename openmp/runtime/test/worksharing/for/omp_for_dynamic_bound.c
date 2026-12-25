// Every iteration of a dynamic loop runs exactly once when threads are bound,
// also if the CPU has different types of core.

// RUN: %libomp-compile
// RUN: env OMP_PROC_BIND=close OMP_PLACES=cores %libomp-run
// RUN: env OMP_PROC_BIND=close OMP_PLACES=threads %libomp-run
// RUN: env OMP_PROC_BIND=spread OMP_PLACES=cores %libomp-run
// RUN: env OMP_PROC_BIND=spread OMP_PLACES=threads %libomp-run
// RUN: env KMP_AFFINITY=compact %libomp-run
// RUN: env KMP_AFFINITY=scatter %libomp-run

#include <omp.h>
#include <stdio.h>
#include <string.h>

enum { N = 20000 };
static int Runs4[N];
static int Runs8[N];

static int check(const int *Runs, const char *Type, int Threads, int Chunk) {
  for (int I = 0; I < N; ++I)
    if (Runs[I] != 1) {
      printf("%s, %d threads, chunk %d: iteration %d ran %d times\n", Type,
             Threads, Chunk, I, Runs[I]);
      return 1;
    }
  return 0;
}

int main(void) {
  int Failed = 0;
  const int Chunks[] = {1, 7, 64};
  for (int Threads = 1; Threads <= omp_get_num_procs(); ++Threads)
    for (int C = 0; C < 3; ++C) {
      const int Chunk = Chunks[C];
      memset(Runs4, 0, sizeof(Runs4));
      memset(Runs8, 0, sizeof(Runs8));
    // The runtime has separate code for 4-byte and 8-byte loop variables.
#pragma omp parallel num_threads(Threads)
      {
#pragma omp for schedule(dynamic, Chunk) nowait
        for (int I = 0; I < N; ++I)
#pragma omp atomic
          ++Runs4[I];
#pragma omp for schedule(nonmonotonic : dynamic, Chunk)
        for (long long I = 0; I < N; ++I)
#pragma omp atomic
          ++Runs8[I];
      }
      Failed += check(Runs4, "int", Threads, Chunk);
      Failed += check(Runs8, "long long", Threads, Chunk);
    }
  return Failed != 0;
}

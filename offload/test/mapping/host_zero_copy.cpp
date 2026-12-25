// RUN: %libomptarget-compilexx-generic -fopenmp-version=51
// RUN: %libomptarget-run-generic copy | %fcheck-generic
// RUN: env LIBOMPTARGET_HOST_ZERO_COPY=true %libomptarget-run-generic zero \
// RUN:   | %fcheck-generic
// REQUIRES: host || riscv64-unknown-linux-gnu

// LIBOMPTARGET_HOST_ZERO_COPY maps data in place. Apart from that, mappings
// behave as with a copy: they are recorded, counted and looked up, and variables
// with a storage of their own keep it.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>

#pragma omp declare target
constexpr static double Constant = 2.5;
int Global = 1;
int GlobalArray[4] = {1, 2, 3, 4};
#pragma omp end declare target

struct List {
  int Before;
  int *Data;
  int N;
};

static int Failures = 0;
#define CHECK(Cond)                                                            \
  do {                                                                         \
    if (!(Cond)) {                                                             \
      printf("line %d: %s\n", __LINE__, #Cond);                                \
      ++Failures;                                                              \
    }                                                                          \
  } while (0)

int main(int argc, char **argv) {
  bool Zero = argc > 1 && !strcmp(argv[1], "zero");
  int Dev = omp_get_default_device(), Host = omp_get_initial_device();
  constexpr int N = 1000;
  int *A = static_cast<int *>(malloc(N * sizeof(int)));
  for (int I = 0; I < N; ++I)
    A[I] = I;

  // Data is where it was, or in a copy.
  CHECK(!omp_target_is_present(A, Dev));
#pragma omp target enter data map(to : A[0 : N])
  CHECK(omp_target_is_present(A, Dev));
  CHECK((omp_get_mapped_ptr(A, Dev) == A) == Zero);
#pragma omp target map(present, tofrom : A[0 : N])
  for (int I = 0; I < N; ++I)
    A[I] += 1;
#pragma omp target update from(present : A[0 : N])
  CHECK(A[0] == 1 && A[N - 1] == N);
  // Two references, so the data stays after the first exit.
#pragma omp target enter data map(to : A[0 : N])
#pragma omp target exit data map(release : A[0 : N])
  CHECK(omp_target_is_present(A, Dev));
#pragma omp target exit data map(delete : A[0 : N])
  CHECK(!omp_target_is_present(A, Dev));
  // The memory of the program is still there.
  CHECK(A[0] == 1 && A[N - 1] == N);

  // Part of an array, not at an aligned address.
#pragma omp target map(tofrom : A[3 : 5])
  A[3] = -1;
  CHECK(A[3] == -1 && A[2] == 3);

  // Variables of the device, constants among them, have their own storage.
  double D = 0;
  int G = 0;
  Global = 7;
#pragma omp target map(from : D, G)
  {
    D = Constant;
    G = Global;
    Global = 9;
  }
  CHECK(D == 2.5 && G == 1 && Global == 7);
#pragma omp target update from(Global)
  CHECK(Global == 9);

  // A struct with a pointer to mapped data.
  List L = {1, A, N};
  int Sum = 0;
#pragma omp target map(tofrom : L, Sum) map(to : L.Data[0 : N])
  for (int I = 0; I < L.N; ++I)
    Sum += L.Data[I] == A[I] ? 1 : 0;
  CHECK(L.Data == A && Sum == N);

  // The pointer of the host must not become one of the device.
  L.Data = GlobalArray;
#pragma omp target map(tofrom : L) map(to : L.Data[0 : 4])
  L.N = L.Data[3];
  CHECK(L.Data == GlobalArray && L.N == 4);

  // Associated memory is used.
  int *P = static_cast<int *>(omp_target_alloc(N * sizeof(int), Dev));
  CHECK(!omp_target_associate_ptr(A, P, N * sizeof(int), 0, Dev));
  L.Data = A;
#pragma omp target map(always, tofrom : A[0 : N])
  A[5] = 50;
#pragma omp target map(tofrom : L) map(to : L.Data[0 : N])
  L.N = L.Data[5];
  CHECK(A[5] == 50 && L.Data == A && L.N == 50);
  CHECK(!omp_target_disassociate_ptr(A, Dev));
  int Back = 0;
  CHECK(
      !omp_target_memcpy(&Back, P, sizeof(int), 0, 5 * sizeof(int), Host, Dev));
  CHECK(Back == 50);
  omp_target_free(P, Dev);

  // A capture by reference in a lambda.
  int Captured = 3;
  auto Add = [&](int X) { return Captured + X; };
  int R = 0;
#pragma omp target map(from : R) map(to : Captured)
  R = Add(4);
  CHECK(R == 7);

  // map(close) asks for a copy.
  void *Close = nullptr;
#pragma omp target data map(close, tofrom : A[0 : N])
  {
#pragma omp target map(from : Close) map(close, tofrom : A[0 : N])
    {
      Close = A;
      A[1] = 11;
    }
  }
  CHECK(Close != A && A[1] == 11);

  // Many threads map the same data.
#pragma omp parallel for num_threads(4)
  for (int I = 0; I < 400; ++I) {
#pragma omp target map(to : A[0 : N])
    if (A[1] != 11)
      abort();
  }
  CHECK(!omp_target_is_present(A, Dev));

  free(A);
  // CHECK: failures: 0
  printf("failures: %d\n", Failures);
  return Failures != 0;
}

// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic | %fcheck-generic
// RUN: env LIBOMP_USE_HIDDEN_HELPER_TASK=0 %libomptarget-run-generic \
// RUN:   | %fcheck-generic
// REQUIRES: host || riscv64-unknown-linux-gnu
// REQUIRES: host-at-least-2-cpus

// Copies and fills by the device memory routines, called on the host and by
// the threads of a group in a region, of sizes on both sides of what a stream
// hands to the group's root.

#include "groups.h"
#include <stdint.h>

static const size_t sizes[] = {1, 4095, 4096, 100000, 3 << 20};
enum { N = sizeof(sizes) / sizeof(sizes[0]), MAX = 3 << 20 };

#pragma omp declare target
static int filled(const unsigned char *p, int v, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (p[i] != (unsigned char)v)
      return 0;
  return 1;
}
#pragma omp end declare target

int main(int argc, char **argv) {
  groups_setup(argv);
  int host = omp_get_initial_device(), a = groups_device(0),
      b = groups_device(1);
  unsigned char *h = malloc(MAX), *pa = omp_target_alloc(MAX, a),
                *pb = omp_target_alloc(MAX, b);
  GROUPS_CHECK(h && pa && pb);

  for (int i = 0; i < N; ++i) {
    size_t n = sizes[i];
    memset(h, i + 1, n);
    GROUPS_CHECK(!omp_target_memcpy(pa, h, n, 0, 0, a, host));
    GROUPS_CHECK(!omp_target_memcpy(pb, pa, n, 0, 0, b, a));
    memset(h, 0, n);
    GROUPS_CHECK(!omp_target_memcpy(h, pb, n, 0, 0, host, b));
    GROUPS_CHECK(filled(h, i + 1, n));
  }

  // Memory of a group is aligned for long vectors, however small it is.
  for (int i = 0; i < 64; ++i) {
    char *p = omp_target_alloc(i + 1, a);
    GROUPS_CHECK(p && (uintptr_t)p % 128 == 0);
    omp_target_free(p, a);
    uintptr_t mapped = 1;
#pragma omp target device(a) map(to : h[i : 100]) map(from : mapped)
    mapped = (uintptr_t)&h[i];
    GROUPS_CHECK(mapped % 128 == 0);
  }

  // A chain of asynchronous copies through both groups.
  for (int i = 0; i < N; ++i) {
    size_t n = sizes[i];
    omp_depend_t d;
#pragma omp depobj(d) depend(inout : h[0])
    memset(h, i + 11, n);
    GROUPS_CHECK(!omp_target_memcpy_async(pa, h, n, 0, 0, a, host, 1, &d));
    GROUPS_CHECK(!omp_target_memcpy_async(pb, pa, n, 0, 0, b, a, 1, &d));
    GROUPS_CHECK(omp_target_memset_async(pa, 0, n, a, 1, &d) == pa);
    GROUPS_CHECK(!omp_target_memcpy_async(h, pb, n, 0, 0, host, b, 1, &d));
#pragma omp taskwait
    GROUPS_CHECK(filled(h, i + 11, n));
#pragma omp depobj(d) destroy
  }

  // In a region, on its initial thread and in a team.
  int bad = 0;
#pragma omp target device(a) map(tofrom : bad) is_device_ptr(pa, pb)
  for (int i = 0; i < N; ++i) {
    size_t n = sizes[i];
    omp_target_memset(pa, i + 21, n, a);
    bad += !filled(pa, i + 21, n);
    bad += omp_target_memcpy(pb, pa, n, 0, 0, a, a) != 0;
    bad += !filled(pb, i + 21, n);
    omp_target_memset(pb, 0, n, a);
    bad += omp_target_memcpy_async(pb, pa, n, 0, 0, a, a, 0, NULL) != 0;
#pragma omp taskwait
    bad += !filled(pb, i + 21, n);
  }
  GROUPS_CHECK(bad == 0);

#pragma omp target parallel num_threads(4) device(a) map(tofrom : bad)         \
    is_device_ptr(pa, pb) reduction(+ : bad)
  {
    int me = omp_get_thread_num();
    size_t part = MAX / 4, off = me * part;
    for (int i = 0; i < 20; ++i) {
      size_t n = sizes[i % 4];
      int v = 1 + me + 4 * i;
      omp_depend_t d;
#pragma omp depobj(d) depend(inout : n)
      omp_target_memset_async(pa + off, v, n, a, 1, &d);
      // One end is the host, one another group. All are this address space.
      bad += omp_target_memcpy_async(pb, pa, n, off, off, a, omp_initial_device,
                                     1, &d) != 0;
      omp_target_memset_async(pa + off, 0, n, a, 1, &d);
      bad += omp_target_memcpy_async(pa, pb, n, off, off, a, a, 1, &d) != 0;
#pragma omp taskwait
      bad += !filled(pa + off, v, n);
      bad += omp_target_memcpy(pb, pa, n, off, off, a, omp_initial_device) != 0;
#pragma omp depobj(d) destroy
    }
  }
  GROUPS_CHECK(bad == 0);

  // From a region of the other group.
#pragma omp target device(b) map(tofrom : bad) is_device_ptr(pa, pb)
  {
    omp_target_memset(pb, 7, 100000, b);
    bad += omp_target_memcpy(pa, pb, 100000, 0, 0, a, b) != 0;
    bad += !filled(pa, 7, 100000);
  }
  GROUPS_CHECK(bad == 0);

  omp_target_free(pa, a);
  omp_target_free(pb, b);
  free(h);
  // CHECK: PASS
  puts("PASS");
  return 0;
}

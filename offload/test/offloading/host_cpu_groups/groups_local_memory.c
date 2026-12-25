// RUN: %libomptarget-compile-generic
// RUN: env LIBOMPTARGET_HOST_CPU_GROUP_TEST_MEMORY=65536 \
// RUN:   OMP_PROC_BIND=close OMP_PLACES=threads \
// RUN:   %libomptarget-run-generic | %fcheck-generic
// RUN: env LIBOMPTARGET_HOST_CPU_GROUP_TEST_MEMORY=65536:busy \
// RUN:   OMP_PROC_BIND=close OMP_PLACES=threads \
// RUN:   %libomptarget-run-generic busy | %fcheck-generic
// RUN: env LIBOMPTARGET_HOST_CPU_GROUP_TEST_MEMORY=65536 OMP_PROC_BIND=false \
// RUN:   %libomptarget-run-generic unbound | %fcheck-generic
// RUN: env OMP_PROC_BIND=close OMP_PLACES=threads \
// RUN:   %libomptarget-run-generic none | %fcheck-generic
// REQUIRES: libomptarget-debug
// REQUIRES: host || riscv64-unknown-linux-gnu
// REQUIRES: host-at-least-2-cpus

// Core-local memory of a CPU group, with ordinary memory standing in for it.
// On a group that has such memory, the null fallback tells what is not
// core-local.

#include "groups.h"
#include <stdint.h>

#pragma omp declare target
static omp_allocator_handle_t make(omp_memspace_handle_t space, int access,
                                   int fallback, size_t pool) {
  omp_alloctrait_t t[3] = {{omp_atk_access, (omp_uintptr_t)access},
                           {omp_atk_fallback, (omp_uintptr_t)fallback},
                           {omp_atk_pool_size, pool}};
  return omp_init_allocator(space, pool ? 3 : 2, t);
}
static int filled(const unsigned char *p, int v, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (p[i] != v)
      return 0;
  return 1;
}
#pragma omp end declare target

int main(int argc, char **argv) {
  groups_setup(argv);
  int dev = groups_device(0);
  const char *mode = argc > 1 ? argv[1] : "bound";
  int bound = !strcmp(mode, "bound"), busy = !strcmp(mode, "busy"),
      none = !strcmp(mode, "none"), bad = 0;

#pragma omp target parallel device(dev) map(tofrom : bad) reduction(+ : bad)
  {
    int me = omp_get_thread_num() + 1;
    omp_allocator_handle_t priv =
        make(omp_low_lat_mem_space, omp_atv_thread, omp_atv_null_fb, 0);
    unsigned char *p = omp_alloc(40000, priv);
    // Without any region the space is served as before: from malloc.
    bad += (p != NULL) != (bound || none);
    if (p) {
      memset(p, me, 40000);
#pragma omp barrier
      bad += !filled(p, me, 40000);
    } else {
#pragma omp barrier
    }
    if (bound) {
      bad += (uintptr_t)p % 128 != 0;
      bad += omp_alloc(40000, priv) != NULL; // full: 40000 of 65536 used
      unsigned char *s = omp_alloc(20000, priv);
      bad += s == NULL;
      p = omp_realloc(p, 1000, priv, priv); // moves, or fails as it is full
      bad += p != NULL && !filled(p, me, 1000);
      omp_free(p, priv);
      omp_free(s, priv);
      unsigned char *c = omp_calloc(1, 25000, priv);
      bad += c == NULL || !filled(c, 0, 25000); // reused and zeroed
      omp_free(c, priv);
      unsigned char *al = omp_aligned_alloc(4096, 100, priv);
      bad += al == NULL || (uintptr_t)al % 4096 != 0;
      omp_free(al, priv);
    }
    omp_destroy_allocator(priv);

    // A pool smaller than the region.
    omp_allocator_handle_t pool =
        make(omp_low_lat_mem_space, omp_atv_thread, omp_atv_null_fb, 3000);
    void *a = omp_alloc(2000, pool), *b = omp_alloc(2000, pool);
    bad += (a != NULL) != (bound || none) || b != NULL;
    omp_free(a, pool);
    b = omp_alloc(2000, pool);
    bad += (b != NULL) != (bound || none);
    omp_free(b, pool);
    omp_destroy_allocator(pool);

    // The default fallback always gives memory.
    unsigned char *big = omp_alloc(1 << 20, omp_thread_mem_alloc);
    bad += big == NULL;
    memset(big, me, 1 << 20);
    bad += !filled(big, me, 1 << 20);
    omp_free(big, omp_thread_mem_alloc);
  }
  GROUPS_CHECK(bad == 0);

  // The clauses reach the same allocator.
#pragma omp target parallel device(dev) uses_allocators(omp_thread_mem_alloc)  \
    map(tofrom : bad) reduction(+ : bad)
  {
    double tile[1024];
#pragma omp parallel num_threads(1) private(tile)                              \
    allocate(omp_thread_mem_alloc : tile)
    {
      for (int i = 0; i < 1024; ++i)
        tile[i] = i;
      bad += tile[1023] != 1023 || (bound && (uintptr_t)tile % 128);
    }
  }
  GROUPS_CHECK(bad == 0);

  // Team memory: only if every CPU of the group reaches the region.
  int cpus = CPU_COUNT(&groups_set[0]), got = -1;
#pragma omp target device(dev) map(tofrom : bad, got)
  {
    omp_allocator_handle_t team =
        make(omp_low_lat_mem_space, omp_atv_pteam, omp_atv_null_fb, 0);
    int *s = NULL;
#pragma omp parallel shared(s) reduction(+ : bad)
    {
#pragma omp single
      s = omp_alloc(sizeof(int) * omp_get_num_threads(), team);
      if (s) {
        s[omp_get_thread_num()] = omp_get_thread_num();
#pragma omp barrier
        for (int i = 0; i < omp_get_num_threads(); ++i)
          bad += s[i] != i;
      } else {
#pragma omp barrier
      }
    }
    got = s != NULL;
    omp_free(s, team);
    omp_destroy_allocator(team);
  }
  GROUPS_CHECK(bad == 0);
  GROUPS_CHECK(got == (none || (cpus <= 2 && !busy)));

  // CHECK: PASS
  puts("PASS");
  return 0;
}

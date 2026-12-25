// RUN: %libomp-compile -D_GNU_SOURCE
// RUN: env OMP_PROC_BIND=close OMP_PLACES=threads %libomp-run
// REQUIRES: linux, affinity, multicpu

// Exercise a device's shared extents while another device repeatedly
// publishes and retires its table. Each worker frees its neighbour's block.
#include "cpu_domain.h"
#include <pthread.h>
#include <stdint.h>
#include <string.h>

enum { Bytes = 32768, Rounds = 512 };
static unsigned char storage[2][Bytes] __attribute__((aligned(4096)));
static int cpus[2], acquires;
static pthread_barrier_t start;

static void *acquire(void *ctx) {
#pragma omp atomic
  ++acquires;
  return ctx;
}

static void exercise(void *arg) {
  (void)arg;
  omp_alloctrait_t t[] = {{omp_atk_access, omp_atv_pteam},
                          {omp_atk_pool_size, Bytes},
                          {omp_atk_fallback, omp_atv_null_fb}};
  omp_allocator_handle_t a = omp_init_allocator(omp_low_lat_mem_space, 3, t);
  unsigned char *p[2];
#pragma omp parallel num_threads(2)
  {
    int me = omp_get_thread_num(), other = 1 - me;
    if (omp_get_num_threads() != 2)
      abort();
#pragma omp single
    pthread_barrier_wait(&start);
    for (int i = 0; i < Rounds; ++i) {
      size_t n = 1 + (i * 193u % 4000), align = 128u << (i % 6);
      p[me] = omp_aligned_calloc(align, 1, n, a);
      uintptr_t addr = (uintptr_t)p[me];
      if (addr - (uintptr_t)storage[0] > Bytes - n || addr % align)
        abort();
      for (size_t j = 0; j < n; ++j)
        if (p[me][j])
          abort();
      memset(p[me], me + 1, n);
#pragma omp barrier
      for (size_t j = 0; j < n; ++j)
        if (p[other][j] != other + 1)
          abort();
      omp_free(p[other], omp_null_allocator);
#pragma omp barrier
    }
#pragma omp single
    {
      void *whole = omp_alloc(Bytes, a);
      CHECK(whole == storage[0], "lost an extent or a pool reservation");
      omp_free(whole, a);
    }
  }
  omp_destroy_allocator(a);
}

static void *root(void *arg) {
  (void)arg;
  cpu_local_region_t r = {Bytes, cpus, 2, cpus[0], 1, acquire, storage[0]};
  if (cpu_domain_enter(1, cpus, 2, NULL) ||
      DOMAIN_API->set_local_memory(1, &r, 1) ||
      cpu_domain_run(exercise, NULL) ||
      DOMAIN_API->set_local_memory(1, NULL, 0))
    abort();
  return NULL;
}

int main(void) {
  int n = 0;
  if (cpu_domain_prepare())
    abort();
  for (int c = 0; c < CPU_SETSIZE && n < 2; ++c)
    if (DOMAIN_API->cpu_allowed(c))
      cpus[n++] = c;
  if (n != 2)
    return 0;

  pthread_t t;
  if (pthread_barrier_init(&start, NULL, 2) ||
      pthread_create(&t, NULL, root, NULL))
    abort();
  pthread_barrier_wait(&start);
  cpu_local_region_t r = {Bytes, cpus, 2, cpus[1], 0, acquire, storage[1]};
  for (int i = 0; i < Rounds; ++i) {
    CHECK(!DOMAIN_API->set_local_memory(2, &r, 1), "publish failed");
    CHECK(!DOMAIN_API->set_local_memory(2, NULL, 0), "retire failed");
  }
  if (pthread_join(t, NULL))
    abort();
  pthread_barrier_destroy(&start);
  CHECK(acquires == 1, "wrong or repeated acquisition");
  return failures != 0;
}

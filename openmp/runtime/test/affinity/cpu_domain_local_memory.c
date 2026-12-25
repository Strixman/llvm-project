// RUN: %libomp-compile -D_GNU_SOURCE
// RUN: env OMP_PROC_BIND=close OMP_PLACES=threads %libomp-run bound
// RUN: env OMP_PROC_BIND=false %libomp-run unbound
// REQUIRES: linux, affinity, multicpu

// Core-local memory of a CPU domain: which thread gets memory from which
// region, what happens when it does not fit, and how it is freed. The regions
// are ordinary memory. With the null fallback, a null pointer means "not
// core-local".

#include "cpu_domain.h"
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define SIZE 65536
static char memory[3][SIZE] __attribute__((aligned(128)));
static int acquired[3], bound, cpus[2];

static void *acquire(void *ctx) {
  int i = (int)(intptr_t)ctx;
  acquired[i]++;
  return i < 2 || acquired[i] > 1 ? memory[i] : NULL;
}

// The region a pointer is in, or -1.
static int region_of(void *p) {
  for (int i = 0; i < 3; ++i)
    if ((char *)p >= memory[i] && (char *)p < memory[i] + SIZE)
      return i;
  return -1;
}

static omp_allocator_handle_t make(omp_memspace_handle_t space, int access,
                                   int fallback, omp_uintptr_t pool) {
  omp_alloctrait_t t[] = {{omp_atk_access, access},
                          {omp_atk_fallback, fallback},
                          {omp_atk_pool_size, pool}};
  return omp_init_allocator(space, pool ? 3 : 2, t);
}

static int all(const char *p, int value, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (p[i] != value)
      return 0;
  return 1;
}

static void private_memory(void *arg) {
  (void)arg;
#pragma omp parallel num_threads(2)
  {
    int me = omp_get_thread_num();
    omp_allocator_handle_t a =
        make(omp_low_lat_mem_space, omp_atv_thread, omp_atv_null_fb, 0);
    CHECK(!omp_alloc(SIZE_MAX, omp_thread_mem_alloc), "overflow on fallback");
    CHECK(!omp_calloc(SIZE_MAX, 2, omp_thread_mem_alloc), "calloc overflow");
    omp_alloctrait_t exclusions[] = {{omp_atk_pinned, omp_atv_true},
                                     {omp_atk_target_access, omp_atv_multiple},
                                     {omp_atk_partition, omp_atv_interleaved},
                                     {omp_atk_atomic_scope, omp_atv_device}};
    for (unsigned i = 0; i < sizeof(exclusions) / sizeof(*exclusions); ++i) {
      omp_alloctrait_t t[] = {{omp_atk_access, omp_atv_thread},
                              {omp_atk_fallback, omp_atv_null_fb},
                              exclusions[i]};
      omp_allocator_handle_t x =
          omp_init_allocator(omp_low_lat_mem_space, 3, t);
      CHECK(x && !omp_alloc(64, x), "unsupported local trait");
      omp_destroy_allocator(x);
    }
    // Churn fragmented extents and check alignment, ownership and merging.
    if (bound) {
      for (int rep = 0; rep < 40; ++rep) {
        char *slots[23];
        for (int i = 0; i < 23; ++i) {
          size_t align = 128u << (i % 4);
          slots[i] = omp_aligned_alloc(align, 17 * i + 1, a);
          CHECK(region_of(slots[i]) == me && !((uintptr_t)slots[i] % align),
                "fragment alignment");
          if (slots[i])
            memset(slots[i], i, 17 * i + 1);
        }
        for (int j = 0; j < 23; ++j) {
          int i = j * 7 % 23;
          CHECK(slots[i] && all(slots[i], i, 17 * i + 1),
                "overlapping extents");
          omp_free(slots[i], a);
        }
      }
    }
    char *p = omp_alloc(40000, a);
    CHECK(region_of(p) == (bound ? me : -1), "memory of another CPU");
    CHECK(!bound || (uintptr_t)p % 128 == 0, "misaligned");
    if (bound) {
      memset(p, me + 1, 40000);
      CHECK(!omp_alloc(40000, a), "more than the region holds");
      CHECK(!omp_alloc(SIZE_MAX - 64, a), "size overflow");
      char *q = omp_alloc(20000, a);
      CHECK(region_of(q) == me, "no second block");
      CHECK(!omp_realloc(p, 60000, a, a), "realloc beyond the region");
      CHECK(all(p, me + 1, 40000), "failed realloc changed the block");
      p = omp_realloc(p, 2000, a, a);
      CHECK(region_of(p) == me && all(p, me + 1, 2000), "realloc");
      omp_free(p, a);
      omp_free(q, a);
      q = omp_calloc(1, SIZE, a); // everything was merged again
      CHECK(region_of(q) == me && all(q, 0, SIZE), "not merged, or not zeroed");
      omp_free(q, a);
      q = omp_aligned_alloc(4096, 100, a);
      CHECK(region_of(q) == me && (uintptr_t)q % 4096 == 0, "alignment");
      omp_free(q, a);
      // To ordinary memory and back.
      q = omp_alloc(100, omp_default_mem_alloc);
      memset(q, 9, 100);
      q = omp_realloc(q, 200, a, omp_default_mem_alloc);
      CHECK(region_of(q) == me && all(q, 9, 100), "realloc from the heap");
      q = omp_realloc(q, 300, omp_default_mem_alloc, a);
      CHECK(region_of(q) == -1 && all(q, 9, 100), "realloc to the heap");
      omp_free(q, omp_default_mem_alloc);
    }
    omp_destroy_allocator(a);

    // The predefined allocator falls back to ordinary memory.
    p = omp_alloc(1000, omp_thread_mem_alloc);
    CHECK(region_of(p) == (bound ? me : -1), "omp_thread_mem_alloc");
    char *big = omp_alloc(2 * SIZE, omp_thread_mem_alloc);
    CHECK(big && region_of(big) == -1, "default fallback");
    memset(big, 1, 2 * SIZE);
    omp_free(big, omp_thread_mem_alloc);
    omp_free(p, omp_thread_mem_alloc);

    // Fallback to another allocator, freed through the first.
    omp_allocator_handle_t last =
        make(omp_default_mem_space, omp_atv_all, omp_atv_default_mem_fb, 0);
    omp_alloctrait_t t[] = {{omp_atk_access, omp_atv_thread},
                            {omp_atk_fallback, omp_atv_allocator_fb},
                            {omp_atk_fb_data, (omp_uintptr_t)last}};
    a = omp_init_allocator(omp_low_lat_mem_space, 3, t);
    big = omp_alloc(2 * SIZE, a);
    CHECK(big && region_of(big) == -1, "allocator fallback");
    omp_free(big, a);
    omp_destroy_allocator(a);
    omp_destroy_allocator(last);

    // A chain can end at omp_thread_mem_alloc, whose own fallback is
    // ordinary memory. Free and realloc must accept the original handle.
    t[2].value = (omp_uintptr_t)omp_thread_mem_alloc;
    last = omp_init_allocator(omp_low_lat_mem_space, 3, t);
    t[2].value = (omp_uintptr_t)last;
    a = omp_init_allocator(omp_low_lat_mem_space, 3, t);
    big = omp_alloc(2 * SIZE, a);
    CHECK(big && region_of(big) == -1, "chained fallback");
    if (big) {
      memset(big, 5, 2 * SIZE);
      char *moved = omp_realloc(big, 3 * SIZE, a, a);
      CHECK(moved && all(moved, 5, 2 * SIZE), "realloc through fallbacks");
      omp_free(moved ? moved : big, a);
    }
    omp_destroy_allocator(a);
    omp_destroy_allocator(last);

    a = make(omp_low_lat_mem_space, omp_atv_thread, omp_atv_null_fb, 3000);
    p = omp_alloc(2000, a);
    CHECK(region_of(p) == (bound ? me : -1), "within the pool");
    CHECK(!omp_alloc(2000, a), "beyond the pool");
    omp_free(p, a);
    p = omp_alloc(3000, a);
    CHECK(region_of(p) == (bound ? me : -1), "the pool was not refilled");
    omp_free(p, a);
    omp_destroy_allocator(a);

    // Memory any thread may use is never core-local.
    a = make(omp_low_lat_mem_space, omp_atv_all, omp_atv_null_fb, 0);
    p = omp_alloc(64, a);
    CHECK(p && region_of(p) == -1, "access:all");
    omp_free(p, a);
    omp_destroy_allocator(a);
  }
}

static void team_memory(void *arg) {
  int want = *(int *)arg;
  omp_allocator_handle_t a =
      make(omp_low_lat_mem_space, omp_atv_pteam, omp_atv_null_fb, 0);
  int *shared = NULL;
#pragma omp parallel num_threads(2) shared(shared)
  {
#pragma omp single
    shared = omp_alloc(2 * sizeof(int), a);
    if (shared) {
      shared[omp_get_thread_num()] = omp_get_thread_num() + 1;
#pragma omp barrier
      CHECK(shared[0] == 1 && shared[1] == 2, "team memory is not shared");
    } else {
#pragma omp barrier
    }
#pragma omp single
    {
      // Ordinary team memory stays ordinary: atomics must work in it.
      void *p = omp_alloc(64, omp_pteam_mem_alloc);
      CHECK(p && region_of(p) == -1, "omp_pteam_mem_alloc");
      omp_free(p, omp_pteam_mem_alloc);
    }
  }
  CHECK(region_of(shared) == want, "wrong region for team memory");
  omp_free(shared, a);
  omp_destroy_allocator(a);
}

static void unavailable(void *arg) {
  (void)arg;
  omp_allocator_handle_t a =
      make(omp_low_lat_mem_space, omp_atv_thread, omp_atv_null_fb, 0);
  CHECK(!omp_alloc(64, a), "unavailable memory");
  if (bound) {
    usleep(300000);
    void *p = omp_alloc(64, a);
    CHECK(region_of(p) == 2, "temporarily busy region did not recover");
    omp_free(p, a);
  }
  omp_destroy_allocator(a);
}

static void *inherited;
static void keep(void *arg) {
  (void)arg;
  inherited = omp_alloc(64, omp_thread_mem_alloc);
}

static void abort_fallback(void *arg) {
  (void)arg;
  omp_allocator_handle_t a =
      make(omp_low_lat_mem_space, omp_atv_thread, omp_atv_abort_fb, 0);
  omp_alloc(2 * SIZE, a);
}

// The exit status of fn in a child process, or minus its signal.
static int in_child(void (*fn)(void)) {
  fflush(NULL);
  pid_t pid = fork();
  if (pid == 0) {
    fn();
    _exit(0);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFSIGNALED(status) ? -WTERMSIG(status) : WEXITSTATUS(status);
}

static void *root(void *arg) {
  (void)arg;
  const int near_both[2] = {cpus[0], cpus[1]};
  cpu_local_region_t r[2] = {
      {SIZE, near_both, 2, cpus[0], 1, acquire, (void *)0},
      {SIZE, near_both, 2, cpus[1], 1, acquire, (void *)1},
  };
  CHECK(cpu_domain_enter(1, cpus, 2, NULL) == 0, "enter failed");
  CHECK(DOMAIN_API->set_local_memory(1, r, 2) == 0, "set_local_memory failed");
  CHECK(!acquired[0] && !acquired[1], "acquired before use");
  cpu_domain_run(private_memory, NULL);
  CHECK(acquired[0] == bound && acquired[1] == bound, "acquired twice");
  int want = 0;
  cpu_domain_run(team_memory, &want);

  // The owner does not let teams share this memory.
  r[1].shareable = 0;
  CHECK(DOMAIN_API->set_local_memory(1, r + 1, 1) == 0,
        "set_local_memory failed");
  want = -1;
  cpu_domain_run(team_memory, &want);
  r[1].shareable = 1;

  // One CPU cannot reach the memory: no sharing.
  r[0].num_cpus = r[1].num_cpus = 1;
  r[1].cpus = near_both + 1;
  CHECK(DOMAIN_API->set_local_memory(1, r, 2) == 0, "set_local_memory failed");
  cpu_domain_run(team_memory, &want);

  // Acquisition can succeed on a later request.
  r[0].ctx = (void *)2;
  CHECK(DOMAIN_API->set_local_memory(1, r, 1) == 0, "set_local_memory failed");
  cpu_domain_run(unavailable, NULL);
  CHECK(acquired[2] == 2 * bound, "wrong acquire count");

  r[0].ctx = (void *)0;
  CHECK(DOMAIN_API->set_local_memory(1, r, 1) == 0, "set_local_memory failed");
  cpu_domain_run(keep, NULL);
  CHECK(region_of(inherited) == (bound ? 0 : -1), "kept block");
  return NULL;
}

static void *aborting_root(void *arg) {
  (void)arg;
  int cpu = cpus[0];
  cpu_local_region_t r = {SIZE, &cpu, 1, cpu, 1, acquire, (void *)0};
  if (cpu_domain_enter(2, &cpu, 1, NULL) ||
      DOMAIN_API->set_local_memory(2, &r, 1))
    _exit(1);
  cpu_domain_run(abort_fallback, NULL);
  return NULL;
}

static void child_frees(void) {
  // It may free what it inherited, and gets no memory of the parent's.
  if (region_of(inherited) >= 0)
    omp_free(inherited, omp_thread_mem_alloc);
  void *p = omp_alloc(64, omp_thread_mem_alloc);
  _exit(p == NULL || region_of(p) >= 0);
}

static void child_aborts(void) {
  fclose(stderr);
  pthread_t t;
  cpu_domain_prepare();
  pthread_create(&t, 0, aborting_root, 0);
  pthread_join(t, 0);
}

int main(int argc, char **argv) {
  bound = argc > 1 && !strcmp(argv[1], "bound");
  int n = 0;
  // The first thread may be bound already; domains use the start-up set.
  CHECK(cpu_domain_prepare() == 0, "prepare failed");
  for (int c = 0; c < CPU_SETSIZE && n < 2; ++c)
    if (DOMAIN_API->cpu_allowed(c))
      cpus[n++] = c;
  if (n < 2)
    return EXIT_SUCCESS;

  const int cpu = cpus[0], bad_cpu = 1 << 24;
  cpu_local_region_t r = {SIZE, &cpu, 1, cpu, 1, acquire, NULL};
  CHECK(DOMAIN_API->set_local_memory(-1, &r, 1), "bad device");
  CHECK(DOMAIN_API->set_local_memory(1, NULL, 1), "no regions");
  CHECK(DOMAIN_API->set_local_memory(1, &r, -1), "bad count");
  cpu_local_region_t b = r;
  b.home_cpu = bad_cpu;
  CHECK(DOMAIN_API->set_local_memory(1, &b, 1), "invalid home CPU");
  b = r;
  b.cpus = &bad_cpu;
  CHECK(DOMAIN_API->set_local_memory(1, &b, 1), "bad CPU");
  b = r;
  b.size = SIZE_MAX;
  CHECK(DOMAIN_API->set_local_memory(1, &b, 1), "size cannot be rounded");
  b.size = 1;
  CHECK(DOMAIN_API->set_local_memory(1, &b, 1), "too small");
  b = r;
  b.acquire = NULL;
  CHECK(DOMAIN_API->set_local_memory(1, &b, 1), "no acquire");
  CHECK(DOMAIN_API->set_local_memory(1, NULL, 0) == 0, "removing nothing");

  pthread_t t;
  pthread_create(&t, 0, root, 0);
  pthread_join(t, 0);
  // A host thread has no core-local memory.
  void *p = omp_alloc(64, omp_thread_mem_alloc);
  CHECK(p && region_of(p) == -1, "host thread");
  omp_free(p, omp_thread_mem_alloc);

  CHECK(in_child(child_frees) == 0, "fork child");
  CHECK(in_child(child_aborts) == -SIGABRT, "abort fallback");
  if (region_of(inherited) >= 0)
    omp_free(inherited, omp_thread_mem_alloc);
  CHECK(DOMAIN_API->set_local_memory(1, NULL, 0) == 0, "remove failed");
  if (!failures)
    printf("passed\n");
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}

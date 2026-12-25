// RUN: %libomptarget-compile-generic
// RUN: env LIBOMPTARGET_HOST_CPU_GROUP_TEST_COPY=1 %libomptarget-run-generic \
// RUN:   | %fcheck-generic
// RUN: env LIBOMPTARGET_HOST_CPU_GROUP_TEST_COPY=300 \
// RUN:   %libomptarget-run-generic late | %fcheck-generic
// RUN: env LIBOMPTARGET_HOST_CPU_GROUP_TEST_COPY=300 KMP_BLOCKTIME=0 \
// RUN:   LIBOMP_NUM_HIDDEN_HELPER_THREADS=1 \
// RUN:   %libomptarget-run-generic | %fcheck-generic
// RUN: env LIBOMPTARGET_HOST_CPU_GROUP_TEST_COPY=300 OMP_CANCELLATION=true \
// RUN:   OMPTARGET_QUERY_COUNT_THRESHOLD=1000000 \
// RUN:   OMPTARGET_QUERY_COUNT_MAX=1000000 \
// RUN:   %libomptarget-run-generic cancel | %fcheck-generic
// RUN: env LIBOMPTARGET_HOST_CPU_GROUP_TEST_COPY=300 \
// RUN:   OMPTARGET_QUERY_COUNT_THRESHOLD=1000000 \
// RUN:   OMPTARGET_QUERY_COUNT_MAX=1000000 \
// RUN:   %libomptarget-run-generic order | %fcheck-generic
// RUN: env LIBOMPTARGET_HOST_CPU_GROUP_TEST_COPY=3:fail \
// RUN:   %libomptarget-run-generic fail 2>&1 | %fcheck-generic
// RUN: env LIBOMPTARGET_HOST_CPU_GROUP_TEST_COPY=3:fail \
// RUN:   %not --crash %libomptarget-run-generic failasync 2>&1 \
// RUN:   | %fcheck-generic --check-prefix=FAIL
// REQUIRES: libomptarget-debug
// REQUIRES: host || riscv64-unknown-linux-gnu
// REQUIRES: host-at-least-2-cpus

// Copies by a copy engine. The one for tests writes the data only when a copy
// completes, at the given query, so whoever does not wait sees the old data.

#include "groups.h"

enum { SIZE = 1 << 16, TILES = 32 };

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
  const char *mode = argc > 1 ? argv[1] : "";
  int late = !strcmp(mode, "late");
  int host = omp_get_initial_device(), dev = groups_device(0), bad = 0;
  unsigned char *h = malloc(SIZE * TILES);
  unsigned char *p = omp_target_alloc(SIZE * TILES, dev);
  GROUPS_CHECK(h && p);
  for (int t = 0; t < TILES; ++t)
    memset(h + t * SIZE, t + 1, SIZE);

  if (!strcmp(mode, "fail")) {
    GROUPS_CHECK(omp_target_memcpy(p, h, SIZE, 0, 0, dev, host) != 0);
    // Only this copy failed.
    // The map of bad is small, so no engine copies it.
#pragma omp target device(dev) map(tofrom : bad)
    bad = 1;
    GROUPS_CHECK(bad == 1);
    puts("PASS");
    return 0;
  }
  if (!strcmp(mode, "failasync")) {
    // FAIL: the copy engine failed to copy
    omp_target_memcpy_async(p, h, SIZE, 0, 0, dev, host, 0, NULL);
#pragma omp taskwait
    puts("not reached");
    return 0;
  }

  // Queues with a kernel after a copy, and a copy after a kernel.
  for (int i = 0; i < 10; ++i) {
    unsigned char *q = h + i * SIZE;
#pragma omp target device(dev) map(tofrom : q[0 : SIZE]) map(tofrom : bad)
    {
      bad += !filled(q, i + 1, SIZE);
      memset(q, i + 101, SIZE);
    }
    GROUPS_CHECK(filled(q, i + 101, SIZE));
    memset(q, i + 1, SIZE);
#pragma omp target nowait device(dev) map(tofrom : q[0 : SIZE])                \
    depend(inout : q)
    q[0] = 0;
#pragma omp taskwait
    GROUPS_CHECK(q[0] == 0);
    q[0] = i + 1;
  }
  GROUPS_CHECK(bad == 0);

  // From the host: many at once.
  for (int t = 0; t < TILES; ++t)
    GROUPS_CHECK(!omp_target_memcpy_async(p, h, SIZE, t * SIZE, t * SIZE, dev,
                                          host, 0, NULL));
#pragma omp taskwait
  GROUPS_CHECK(!memcmp(p, h, SIZE * TILES));

  if (!strcmp(mode, "cancel")) {
    // Copies in progress complete even if their taskgroup is cancelled.
#pragma omp target parallel num_threads(4) device(dev) map(tofrom : bad)       \
    is_device_ptr(p) reduction(+ : bad)
    {
      unsigned char *tile = malloc(SIZE);
#pragma omp taskgroup
      {
#pragma omp task shared(bad)
        {
          bad += omp_target_memcpy_async(tile, p, SIZE, 0, 0, dev, dev, 0,
                                         NULL) != 0;
#pragma omp cancel taskgroup
        }
      }
      bad += !filled(tile, 1, SIZE);
      free(tile);
    }
    GROUPS_CHECK(bad == 0);
  }

  if (!strcmp(mode, "order")) {
    // A thread that waits for a copy first runs the tasks that are ready, even
    // if they are older. Nobody else can run them here.
#pragma omp target parallel num_threads(2) device(dev) map(tofrom : bad)       \
    is_device_ptr(p) reduction(+ : bad)
    {
      static int done;
      if (omp_get_thread_num() == 0) {
        unsigned char *tile = malloc(SIZE);
        memset(tile, 0, SIZE);
        int early = 0, ran = 0;
        for (int i = 0; i < 20; ++i)
#pragma omp task shared(early, ran)
        {
          ++ran;
          early += ((volatile unsigned char *)tile)[SIZE - 1] != 0;
        }
        bad += omp_target_memcpy_async(tile, p, SIZE, 0, 0, dev, dev, 0,
                                       NULL) != 0;
#pragma omp taskwait
        bad += early != 0 || ran != 20 || !filled(tile, 1, SIZE);
        free(tile);
#pragma omp atomic write
        done = 1;
      } else {
        int stop;
        do {
#pragma omp atomic read
          stop = done;
        } while (!stop);
      }
    }
    GROUPS_CHECK(bad == 0);

    // Copies in tasks that wait for them. While such a task waits, its thread
    // must not begin the older ones in its deque, but it completes the copy.
#pragma omp target parallel num_threads(2) device(dev) map(tofrom : bad)       \
    is_device_ptr(p) reduction(+ : bad)
    {
      static int done;
      if (omp_get_thread_num() == 0) {
        int wrong = 0;
        for (int t = 0; t < TILES; ++t)
#pragma omp task shared(wrong)
        {
          unsigned char *tile = malloc(SIZE);
          memset(tile, 0, SIZE);
          wrong += omp_target_memcpy_async(tile, p, SIZE, 0, t * SIZE, dev, dev,
                                           0, NULL) != 0;
#pragma omp task
          sched_yield();
#pragma omp taskwait
          wrong += !filled(tile, t + 1, SIZE);
          free(tile);
        }
#pragma omp taskwait
        bad += wrong;
#pragma omp atomic write
        done = 1;
      } else {
        int stop;
        do {
#pragma omp atomic read
          stop = done;
        } while (!stop);
      }
    }
    GROUPS_CHECK(bad == 0);
  }

  // Two tiles per thread: one is computed on while the other one is filled.
#pragma omp target parallel num_threads(4) device(dev) map(tofrom : bad)       \
    is_device_ptr(p) reduction(+ : bad)
  {
    unsigned char *tile[2] = {malloc(SIZE), malloc(SIZE)};
    memset(tile[0], 0, SIZE);
    memset(tile[1], 0, SIZE);
    int me = omp_get_thread_num(), n = omp_get_num_threads(), k = 0;
    omp_target_memcpy_async(tile[0], p, SIZE, 0, me * SIZE, dev, dev, 0, NULL);
    // Nobody waited for it, so it cannot have completed.
    bad += late && tile[0][SIZE - 1] != 0;
    for (int t = me; t < TILES; t += n, k ^= 1) {
#pragma omp taskwait
      if (t + n < TILES)
        omp_target_memcpy_async(tile[!k], p, SIZE, 0, (t + n) * SIZE, dev, dev,
                                0, NULL);
      bad += !filled(tile[k], t + 1, SIZE);
    }
    // A blocking copy, and an asynchronous one without other threads.
    bad += omp_target_memcpy(tile[0], p, SIZE, 0, SIZE, dev, dev) != 0;
    bad += !filled(tile[0], 2, SIZE);
#pragma omp parallel num_threads(1) reduction(+ : bad)
    {
      omp_target_memcpy_async(tile[1], p, SIZE, 0, 2 * SIZE, dev, dev, 0, NULL);
#pragma omp taskwait
      bad += !filled(tile[1], 3, SIZE);
    }
    // A barrier completes them as well.
    omp_target_memcpy_async(tile[0], p, SIZE, 0, 4 * SIZE, dev, dev, 0, NULL);
#pragma omp barrier
    bad += !filled(tile[0], 5, SIZE);
    free(tile[0]);
    free(tile[1]);
  }
  GROUPS_CHECK(bad == 0);

  omp_target_free(p, dev);
  free(h);
  // CHECK: PASS
  puts("PASS");
  return 0;
}

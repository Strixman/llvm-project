// clang-format off
// REQUIRES: ompt
// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic -DUSM
// RUN: %libomptarget-run-generic stock > %t.stock
// RUN: %libomptarget-run-generic > %t.groups
// RUN: diff %t.stock %t.groups
// RUN: %fcheck-generic --check-prefix=USM --input-file %t.groups
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic stock > %t.stock
// RUN: %libomptarget-run-generic > %t.groups
// RUN: diff %t.stock %t.groups
// RUN: %fcheck-generic --check-prefix=COPY --input-file %t.groups
// clang-format on

// Zero copy on a CPU group is proven, not assumed: an OMPT tool records every
// target data operation, keeps allocations apart from transfers and counts
// the transferred bytes whose host range overlaps the payload. With
// requires unified_shared_memory nothing of the payload is copied and a
// mapped heap buffer keeps its host address; without it the payload is
// copied (the positive control: a tool that sees nothing fails) and the
// buffer gets another address. close maps copy in both. omp_target_is_accessible
// keeps its stock answer. Each build also runs
// on stock host device 0 ("stock"), and its whole output, mapping counts,
// present, always, update and mappers included, must equal the group's. Two
// target tasks updating disjoint halves of an array give the right result.

// USM: payload bytes transferred 0
// USM: device address is host 1
// USM: close map copied 1
// USM: halves ok
// USM: halves bytes transferred 0
// COPY: payload bytes transferred {{[1-9][0-9]*}}
// COPY: device address is host 0
// COPY: close map copied 1
// COPY: halves ok
// COPY: halves bytes transferred {{[1-9][0-9]*}}

#include "groups.h"
#include <omp-tools.h>
#include <stdint.h>

#ifdef USM
#pragma omp requires unified_shared_memory
#endif

enum { N = 8192 };
static char *payload, *small;
static size_t allocs, deletes, transfers;
static size_t payload_size, small_size, payload_bytes, small_bytes;

static size_t overlap(const char *a, size_t n, const char *lo, size_t len) {
  // The host and payload can be different allocations. Compare address
  // distances without ordering unrelated pointers or forming end pointers.
  if (!a || !lo || !len || !n)
    return 0;
  uintptr_t x = (uintptr_t)a, y = (uintptr_t)lo;
  if (x < y) {
    if (y - x >= n)
      return 0;
    n -= y - x;
  } else {
    if (x - y >= len)
      return 0;
    len -= x - y;
  }
  return n < len ? n : len;
}

static void on_data_op(ompt_scope_endpoint_t endpoint, ompt_data_t *task,
                       ompt_data_t *target, ompt_id_t *op_id,
                       ompt_target_data_op_t optype, void *src, int src_dev,
                       void *dest, int dest_dev, size_t bytes,
                       const void *codeptr) {
  if (endpoint != ompt_scope_begin)
    return;
  const char *host;
  switch (optype) {
  case ompt_target_data_alloc:
  case ompt_target_data_alloc_async:
    __atomic_fetch_add(&allocs, 1, __ATOMIC_RELAXED);
    return;
  case ompt_target_data_delete:
  case ompt_target_data_delete_async:
    __atomic_fetch_add(&deletes, 1, __ATOMIC_RELAXED);
    return;
  case ompt_target_data_transfer_to_device:
  case ompt_target_data_transfer_to_device_async:
    host = src;
    break;
  case ompt_target_data_transfer_from_device:
  case ompt_target_data_transfer_from_device_async:
    host = dest;
    break;
  default: // allocations, deletes and associations move no payload
    return;
  }
  __atomic_fetch_add(&transfers, 1, __ATOMIC_RELAXED);
  __atomic_fetch_add(&payload_bytes,
                     overlap(host, bytes, payload, payload_size),
                     __ATOMIC_RELAXED);
  __atomic_fetch_add(&small_bytes, overlap(host, bytes, small, small_size),
                     __ATOMIC_RELAXED);
}

static int init(ompt_function_lookup_t lookup, int device, ompt_data_t *data) {
  ompt_set_callback_t set = (ompt_set_callback_t)lookup("ompt_set_callback");
  return set && set(ompt_callback_target_data_op_emi,
                    (ompt_callback_t)on_data_op) == ompt_set_always;
}
static void fini(ompt_data_t *data) {}
ompt_start_tool_result_t *ompt_start_tool(unsigned int version,
                                          const char *runtime) {
  static ompt_start_tool_result_t tool = {init, fini, {0}};
  return &tool;
}

typedef struct {
  int len;
  int *data;
} vec;
#pragma omp declare mapper(vec v) map(v, v.data[0 : v.len])

int main(int argc, char **argv) {
  int d = 0;
  if (argc < 2 || strcmp(argv[1], "stock")) {
    groups_setup(argv);
    d = groups_device(0);
  }
  char control[32];
  GROUPS_CHECK(overlap(control, 4, NULL, 0) == 0);
  GROUPS_CHECK(overlap(control + 2, 8, control + 6, 12) == 4);
  GROUPS_CHECK(overlap(control + 6, 12, control + 2, 8) == 4);
  GROUPS_CHECK(overlap(control, 6, control + 6, 12) == 0);
  payload_size = N * sizeof(int);
  payload = malloc(payload_size);
  GROUPS_CHECK(payload);
  int *p = (int *)payload;
  for (int i = 0; i < N; ++i)
    p[i] = i;
  void *seen = NULL;
#pragma omp target device(d) map(tofrom : p[0 : N]) map(from : seen)
  {
    seen = p;
    for (int i = 0; i < N; ++i)
      p[i] *= 2;
  }
  int ok = 1;
  for (int i = 0; i < N; ++i)
    ok &= p[i] == 2 * i;
  GROUPS_CHECK(ok);
  printf("payload bytes transferred %zu\n", payload_bytes);
  printf("device address is host %d\n", seen == (void *)p);
  // O17: the group device gives the stock answer (the diff checks it).
  printf("accessible %d\n", omp_target_is_accessible(p, payload_size, d));

  small_size = 64;
  small = malloc(small_size);
  GROUPS_CHECK(small);
  memset(small, 1, small_size);
  char *s = small;
#pragma omp target device(d) map(close, tofrom : s[0 : 64])
  s[0] = 2;
  printf("close map copied %d\n", small_bytes > 0 && s[0] == 2);

  // Mapping semantics, printed for comparison with the stock host device.
  int x = 1, y = 0, before;
#pragma omp target enter data device(d) map(to : x)
  printf("present after enter %d\n", omp_target_is_present(&x, d));
#pragma omp target device(d) map(present, tofrom : x) map(from : before)
  {
    before = x;
    x += 1;
  }
  printf("present region saw %d, host now %d\n", before, x);
#pragma omp target update device(d) from(x)
  printf("after update %d\n", x);
  x = 10;
#pragma omp target device(d) map(always, to : x) map(from : y)
  y = x;
  printf("always gave %d\n", y);
#pragma omp target exit data device(d) map(delete : x)
  printf("present after delete %d\n", omp_target_is_present(&x, d));
  int buf[4] = {1, 2, 3, 4};
  vec v = {4, buf};
#pragma omp target device(d) map(tofrom : v)
  for (int i = 0; i < v.len; ++i)
    v.data[i] *= 3;
  printf("mapper %d %d\n", buf[0], buf[3]);

  // Two target tasks update disjoint halves of one array.
  int *a = malloc(N * sizeof(int));
  GROUPS_CHECK(a);
  payload = (char *)a;
  payload_bytes = 0;
  for (int i = 0; i < N; ++i)
    a[i] = 0;
  for (int h = 0; h < 2; ++h) {
    int lo = h * N / 2;
#pragma omp target nowait device(d) map(tofrom : a[lo : N / 2]) firstprivate(lo)
    for (int i = lo; i < lo + N / 2; ++i)
      a[i] = i + 1;
  }
#pragma omp taskwait
  ok = 1;
  for (int i = 0; i < N; ++i)
    ok &= a[i] == i + 1;
  printf("halves %s\n", ok ? "ok" : "wrong");
  printf("halves bytes transferred %zu\n", payload_bytes);
  printf("operations: alloc %zu delete %zu transfer %zu\n", allocs, deletes,
         transfers);
  free(a);
  free(small);
  free(p);
  return 0;
}

// clang-format off
// RUN: %libomp-compile -D_GNU_SOURCE
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=close %libomp-run
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=spread %libomp-run
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=primary %libomp-run primary
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=spread,close %libomp-run nested
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=close,spread %libomp-run wrap
// RUN: env OMP_PLACES=cores OMP_PROC_BIND=spread,close %libomp-run cores
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=close %libomp-run outside
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=spread %libomp-run outside
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=primary %libomp-run outside primary
// RUN: env OMP_PLACES=threads OMP_PROC_BIND=spread,close %libomp-run outside nested
// RUN: env KMP_AFFINITY=verbose,granularity=fine,compact %libomp-run
// RUN: env KMP_AFFINITY=granularity=socket,compact,duplicates %libomp-run single
// REQUIRES: linux, affinity, multicpu
// clang-format on

#include "cpu_domain.h"
#include <pthread.h>
#include <string.h>
#include <unistd.h>

static int cpus[CPU_SETSIZE], count, places, device, nested, primary, wrap;
static int wrapped;
static unsigned char admitted[CPU_SETSIZE];
static cpu_set_t expected[CPU_SETSIZE];

static void check_place(void) {
  int me = omp_get_place_num(), part[CPU_SETSIZE];
  int n = omp_get_partition_num_places();
  CHECK(omp_get_num_places() == places, "wrong local place count");
  CHECK(me >= 0 && me < places, "current place outside domain");
  CHECK(n > 0 && n <= places, "invalid partition size");
  if (me < 0 || me >= places || n <= 0 || n > places)
    return;
  if (primary)
    CHECK(me == 0, "primary binding changed place");
  omp_get_partition_place_nums(part);
  int found = 0;
  for (int i = 0; i < n; ++i) {
    CHECK(part[i] >= 0 && part[i] < places, "nonlocal partition index");
    if (i) {
      CHECK(part[i] == (part[i - 1] + 1) % places, "nonconsecutive partition");
      if (part[i] == 0)
        __atomic_store_n(&wrapped, 1, __ATOMIC_RELAXED);
    }
    found |= part[i] == me;
  }
  CHECK(found, "current place absent from partition");
  cpu_set_t actual;
  CPU_ZERO(&actual);
  CHECK(!sched_getaffinity(0, sizeof(actual), &actual),
        "affinity query failed");
  CHECK(CPU_EQUAL(&actual, &expected[me]), "wrong affinity mask");
  CHECK(CPU_ISSET(sched_getcpu(), &expected[me]), "outside current place");

  char display[8192];
  omp_capture_affinity(display, sizeof(display), "%A");
  cpu_set_t shown;
  CPU_ZERO(&shown);
  for (char *s = display; *s;) {
    char *end;
    long first = strtol(s, &end, 10), last = first;
    if (end == s)
      abort();
    if (*end == '-')
      last = strtol(end + 1, &end, 10);
    if (first < 0 || first > last || last >= CPU_SETSIZE)
      abort();
    for (long i = first; i <= last; ++i)
      CPU_SET(i, &shown);
    s = end + (*end == ',');
  }
  CHECK(CPU_EQUAL(&shown, &expected[me]), "wrong displayed CPUs");
}

static void region(void *unused) {
  check_place();
  CHECK(omp_get_partition_num_places() == places, "root partition not reset");
  for (int p = 0; p < places; ++p) {
    int ids[CPU_SETSIZE], n = omp_get_place_num_procs(p);
    CHECK(n == CPU_COUNT(&expected[p]), "wrong place size");
    if (n <= 0 || n > CPU_SETSIZE)
      continue;
    omp_get_place_proc_ids(p, ids);
    cpu_set_t reported;
    CPU_ZERO(&reported);
    for (int i = 0; i < n; ++i)
      CPU_SET(ids[i], &reported);
    CHECK(CPU_EQUAL(&reported, &expected[p]), "wrong OS IDs");
  }
  CHECK(!omp_get_place_num_procs(places), "global place exposed");
  omp_display_affinity("root %A");
  int threads = nested && !wrap && places >= 2 ? 2 : places;
  int ran = 0, visits[CPU_SETSIZE] = {0};
#pragma omp parallel num_threads(threads) reduction(+ : ran)
  {
    ++ran;
    check_place();
    int me = omp_get_place_num();
    if (me >= 0 && me < places) {
#pragma omp atomic
      visits[me]++;
    }
    if (nested) {
#pragma omp parallel num_threads(2)
      {
        CHECK(omp_get_num_threads() == 2, "nested team missing");
        check_place();
      }
      check_place();
    }
  }
  CHECK(ran == threads, "wrong team size");
  if (threads == places && !primary)
    for (int p = 0; p < places; ++p)
      CHECK(visits[p] == 1, "wrong thread distribution");
  check_place();
}

static void *root(void *unused) {
  if (cpu_domain_enter(device, cpus, count, admitted))
    abort();
  if (cpu_domain_run(region, NULL) || cpu_domain_run(region, NULL))
    abort();
  return NULL;
}

static void exercise(void) {
  if (!count)
    return;
  ++device;
  pthread_t t;
  if (pthread_create(&t, NULL, root, NULL) || pthread_join(t, NULL))
    abort();
  if (wrap && places >= 4)
    CHECK(wrapped, "no wrapped partition exercised");
  printf("device %d cpus %d places %d wrapped %d\n", device, count, places,
         wrapped);
  count = places = wrapped = 0;
}

static void add_cpu(int cpu, int outside) {
  admitted[count] = outside;
  cpus[count++] = cpu;
  CPU_ZERO(&expected[places]);
  CPU_SET(cpu, &expected[places]);
  ++places;
}

int main(int argc, char **argv) {
  cpu_set_t start;
  if (sched_getaffinity(0, sizeof(start), &start))
    abort();
  const char *mode = argv[argc - 1];
  primary = !strcmp(mode, "primary");
  wrap = !strcmp(mode, "wrap");
  int cores = !strcmp(mode, "cores");
  nested = wrap || cores || !strcmp(mode, "nested");
  if (argc > 1 && !strcmp(argv[1], "outside")) {
    // Re-exec so topology discovery sees only the CPU we leave on the host.
    cpu_set_t one;
    CPU_ZERO(&one);
    char list[8192] = "";
    for (int c = 0; c < CPU_SETSIZE; ++c)
      if (CPU_ISSET(c, &start)) {
        if (!CPU_COUNT(&one))
          CPU_SET(c, &one);
        else
          snprintf(list + strlen(list), sizeof(list) - strlen(list), "%d,", c);
      }
    if (!*list || sched_setaffinity(0, sizeof(one), &one))
      abort();
    execl("/proc/self/exe", argv[0], "admit", list, mode, (char *)NULL);
    abort();
  }
  if (!inside(&start) || last_cpu() < 0 || cpu_domain_prepare())
    abort();
  if (!strcmp(mode, "single")) {
    // A compact host list can repeat a socket mask for every hardware
    // thread. Only the CPU in this domain may contribute a place.
    for (int c = CPU_SETSIZE - 1; c >= 0; --c)
      if (CPU_ISSET(c, &start)) {
        add_cpu(c, 0);
        break;
      }
    exercise();
  } else if (argc > 2 && !strcmp(argv[1], "admit")) {
    for (char *p = strtok(argv[2], ","); p; p = strtok(NULL, ","))
      add_cpu(atoi(p), 1);
    exercise();
  } else {
    int host = omp_get_num_places();
    CHECK(host > 0 && host <= CPU_SETSIZE, "invalid host places");
    if (!cores) {
      int index = 0;
      cpu_set_t sparse;
      CPU_ZERO(&sparse);
      for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &start) && index++ % 2 == 0)
          CPU_SET(c, &sparse);
      for (int p = 0; p < host; ++p) {
        int ids[CPU_SETSIZE];
        CHECK(omp_get_place_num_procs(p) == 1, "expected thread places");
        omp_get_place_proc_ids(p, ids);
        if (CPU_ISSET(ids[0], &sparse))
          add_cpu(ids[0], 0);
      }
      CHECK(count == CPU_COUNT(&sparse), "sparse CPUs missing");
      exercise();
    }
    if (cores) {
      // Keep whole cores in every other place and split the rest.
      for (int p = 0; p < host; ++p) {
        int ids[CPU_SETSIZE], n = omp_get_place_num_procs(p);
        omp_get_place_proc_ids(p, ids);
        add_cpu(ids[0], 0);
        if (p % 2 == 0)
          for (int i = 1; i < n; ++i) {
            cpus[count++] = ids[i];
            CPU_SET(ids[i], &expected[places - 1]);
          }
      }
      exercise();
    }
    // Alternate places, or split the first two siblings of each SMT core
    // between different domains. A partial core must never grow back.
    for (int side = 0; side < 2; ++side) {
      for (int p = 0; p < host; ++p) {
        int ids[CPU_SETSIZE], n = omp_get_place_num_procs(p);
        omp_get_place_proc_ids(p, ids);
        if (cores && n > side)
          add_cpu(ids[side], 0);
        else if (!cores && p % 2 == side)
          add_cpu(ids[0], 0);
      }
      exercise();
    }
    CHECK(omp_get_num_places() == host, "host list changed");
  }
  if (failures)
    return EXIT_FAILURE;
  puts("passed");
  return EXIT_SUCCESS;
}

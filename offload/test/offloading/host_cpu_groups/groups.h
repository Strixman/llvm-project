//===- groups.h - Set-up shared by the CPU-group tests ----------*- C -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Each test builds two groups, "a" and "b", from the two halves of its own
// CPU mask (a single CPU gives one group), sets LIBOMPTARGET_HOST_CPU_GROUPS
// and runs itself again, so the plugin reads the variable at start-up.
//
//===----------------------------------------------------------------------===//

#ifndef GROUPS_H
#define GROUPS_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__x86_64__)
#define GROUPS_PLUGIN "x86_64"
#elif defined(__aarch64__)
#define GROUPS_PLUGIN "aarch64"
#elif defined(__riscv) && __riscv_xlen == 64
#define GROUPS_PLUGIN "riscv64"
#elif defined(__s390x__)
#define GROUPS_PLUGIN "s390x"
#else
#define GROUPS_PLUGIN "unknown"
#endif

#define GROUPS_CHECK(Cond)                                                     \
  do {                                                                         \
    if (!(Cond)) {                                                             \
      fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #Cond); \
      abort();                                                                 \
    }                                                                          \
  } while (0)

// The CPUs of group 0 ("a") and group 1 ("b").
static cpu_set_t groups_set[2];
static int groups_count;

static void groups_split(void) {
  cpu_set_t mask;
  GROUPS_CHECK(!sched_getaffinity(0, sizeof(mask), &mask));
  int n = CPU_COUNT(&mask), seen = 0;
  CPU_ZERO(&groups_set[0]);
  CPU_ZERO(&groups_set[1]);
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
    if (CPU_ISSET(cpu, &mask))
      CPU_SET(cpu, &groups_set[seen++ < (n + 1) / 2 ? 0 : 1]);
  groups_count = n > 1 ? 2 : 1;
}

static int groups_print(char *out, size_t size) {
  int len = 0;
  for (int g = 0; g < groups_count; ++g) {
    len += snprintf(out + len, size - len, "%s%c:", g ? ";" : "", 'a' + g);
    int first = 1;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
      if (CPU_ISSET(cpu, &groups_set[g])) {
        len += snprintf(out + len, size - len, "%s%d", first ? "" : ",", cpu);
        first = 0;
      }
  }
  return len;
}

// Read the groups back from the variable this file wrote. The second run
// cannot use its own mask: a binding policy may already have narrowed the
// initial thread to one place before main.
static void groups_parse(const char *value) {
  groups_count = 0;
  CPU_ZERO(&groups_set[0]);
  CPU_ZERO(&groups_set[1]);
  for (const char *p = value; *p && groups_count < 2;) {
    GROUPS_CHECK(p[1] == ':');
    p += 2;
    for (;;) {
      char *end;
      long cpu = strtol(p, &end, 10);
      GROUPS_CHECK(end != p && cpu >= 0 && cpu < CPU_SETSIZE);
      CPU_SET(cpu, &groups_set[groups_count]);
      p = end;
      if (*p != ',')
        break;
      ++p;
    }
    ++groups_count;
    if (*p == ';')
      ++p;
  }
  GROUPS_CHECK(groups_count > 0);
}

// In the first run: set the variable and run again (never returns). In the
// second run: fill groups_set and return.
static void groups_setup(char **argv) {
  if (getenv("LIBOMPTARGET_HOST_CPU_GROUPS")) {
    groups_parse(getenv("LIBOMPTARGET_HOST_CPU_GROUPS"));
    return;
  }
  groups_split();
  static char value[16 * CPU_SETSIZE];
  groups_print(value, sizeof(value));
  GROUPS_CHECK(!setenv("LIBOMPTARGET_HOST_CPU_GROUPS", value, 1));
  execv("/proc/self/exe", argv);
  perror("execv");
  exit(1);
}

// The device number of group g, found by UID.
static int groups_device(int g) {
  char uid[64];
  snprintf(uid, sizeof(uid), GROUPS_PLUGIN "-cpugroup-%c", 'a' + g);
  int d = omp_get_device_from_uid(uid);
  GROUPS_CHECK(d >= 0 && d < omp_get_num_devices() &&
               d != omp_get_initial_device());
  return d;
}

#endif

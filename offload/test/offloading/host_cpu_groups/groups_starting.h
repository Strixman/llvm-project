//===- groups_starting.h - Hold a device root in Starting -------*- C -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef GROUPS_STARTING_H
#define GROUPS_STARTING_H

#include "groups.h"
#include <dlfcn.h>
#include <pthread.h>
#include <signal.h>

// Interpose only the launcher creating the root, identified by its blocked
// signals and the test's distinct stack size. Until pthread_create returns,
// the handle cannot have been recorded, even if the root already reported.
static _Thread_local int hold_root;
static int starting, resume_creator;
int pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                   void *(*fn)(void *), void *arg) {
  typedef int (*create_fn)(pthread_t *, const pthread_attr_t *,
                           void *(*)(void *), void *);
  create_fn real = (create_fn)dlsym(RTLD_NEXT, "pthread_create");
  GROUPS_CHECK(real);
  int rc = real(thread, attr, fn, arg);
  if (!rc && hold_root && attr) {
    size_t size;
    sigset_t mask;
    GROUPS_CHECK(!pthread_attr_getstacksize(attr, &size));
    GROUPS_CHECK(!pthread_sigmask(SIG_SETMASK, NULL, &mask));
    if (size == 5632 * 1024 && sigismember(&mask, SIGUSR1) &&
        sigismember(&mask, SIGUSR2)) {
      hold_root = 0;
      __atomic_store_n(&starting, 1, __ATOMIC_RELEASE);
      while (!__atomic_load_n(&resume_creator, __ATOMIC_ACQUIRE))
        sched_yield();
    }
  }
  return rc;
}

static void wait_for_start(void) {
  while (!__atomic_load_n(&starting, __ATOMIC_ACQUIRE))
    sched_yield();
}

static void resume_start(void) {
  __atomic_store_n(&resume_creator, 1, __ATOMIC_RELEASE);
}

#endif

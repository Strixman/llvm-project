// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --implicit-check-not=error

// The process ends while target regions are pending or running. Target tasks of
// the thread that ends it complete, after the program's own exit handlers.
// Regions of other threads are left alone, even if they never end.

// CHECK: pending: 20 processes ok
// CHECK: handler: 20 processes ok
// CHECK: endless: 5 processes ok
// CHECK: launching: 20 processes ok
// CHECK: routines: 20 processes ok
// CHECK: startup: 40 processes ok

// host_cpu_groups/groups_exit_threads.c includes this file.
#include <omp.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int started, stopping;

static void wait_for(int *flag) {
  while (!__atomic_load_n(flag, __ATOMIC_ACQUIRE))
    usleep(50);
}

static void *endless(void *arg) {
  int *s = &started;
#pragma omp target firstprivate(s)
  {
    __atomic_store_n(s, 1, __ATOMIC_RELEASE);
    for (;;)
      pause();
  }
  return arg;
}

static void *launching(void *arg) {
  for (;;) {
#pragma omp target
    usleep(20);
    __atomic_store_n(&started, 1, __ATOMIC_RELEASE);
  }
  return arg;
}

// Register an ordinary root but race the first hidden helper task with exit.
// A serial root need not have an active parallel region to own task storage.
static void *startup(void *arg) {
  (void)omp_get_max_threads();
  __atomic_store_n(&started, 1, __ATOMIC_RELEASE);
#pragma omp target nowait
  usleep(100);
#pragma omp taskwait
  return arg;
}

static void *routines(void *arg) {
  int dev = omp_get_default_device(), host = omp_get_initial_device();
  char data[64] = {0};
  for (;;) {
    void *p = omp_target_alloc(sizeof(data), dev);
    omp_target_memcpy(p, data, sizeof(data), 0, 0, dev, host);
    omp_target_is_present(data, dev);
    omp_target_free(p, dev);
    __atomic_store_n(&started, 1, __ATOMIC_RELEASE);
  }
  return arg;
}

static void stop_region(void) {
  __atomic_store_n(&stopping, 1, __ATOMIC_RELEASE);
#pragma omp taskwait
}

// Each target task writes one byte to standard output, which is a pipe.
static int child(const char *mode, int us) {
  pthread_t t;
  if (!strcmp(mode, "pending")) {
    for (int i = 0; i < 8; ++i) {
#pragma omp target nowait firstprivate(us)
      {
        usleep(us);
        if (write(1, "x", 1) != 1)
          abort();
      }
    }
  } else if (!strcmp(mode, "handler")) {
    if (atexit(stop_region))
      return 1;
    int *s = &started, *e = &stopping;
#pragma omp target nowait firstprivate(s, e)
    {
      __atomic_store_n(s, 1, __ATOMIC_RELEASE);
      while (!__atomic_load_n(e, __ATOMIC_ACQUIRE))
        usleep(50);
    }
    wait_for(&started);
  } else {
    void *(*other)(void *) = !strcmp(mode, "endless")     ? endless
                             : !strcmp(mode, "launching") ? launching
                             : !strcmp(mode, "startup")   ? startup
                                                          : routines;
    if (pthread_create(&t, NULL, other, NULL))
      return 1;
    wait_for(&started);
    usleep(us);
  }
  return 0;
}

int main(int argc, char **argv) {
  if (argc > 1) {
#ifdef USE_GROUPS
    groups_setup(argv);
#endif
    return child(argv[1], atoi(argv[2]));
  }
  const struct {
    const char *name;
    int trials;
    int expected_bytes;
  } modes[] = {{"pending", 20, 8},   {"handler", 20, 0},  {"endless", 5, 0},
               {"launching", 20, 0}, {"routines", 20, 0}, {"startup", 40, 0}};
  int failures = 0;
  for (size_t m = 0; m < sizeof(modes) / sizeof(modes[0]); ++m) {
    const char *mode = modes[m].name;
    int n = modes[m].trials;
    int failed = 0;
    for (int i = 0; i < n; ++i) {
      char us[16], buffer[64];
      int fd[2], status, bytes = 0, got;
      snprintf(us, sizeof(us), "%d",
               !strcmp(mode, "startup") ? i * 15 : 100 + i * 97);
      fflush(NULL);
      if (pipe(fd))
        return 1;
      pid_t pid = fork();
      if (!pid) {
        dup2(fd[1], 1);
        close(fd[0]);
        close(fd[1]);
        execl("/proc/self/exe", argv[0], mode, us, (char *)NULL);
        _exit(1);
      }
      close(fd[1]);
      // A hang shows as the parent being killed by this alarm.
      alarm(60);
      while ((got = read(fd[0], buffer, sizeof(buffer))) > 0)
        bytes += got;
      if (pid < 0 || waitpid(pid, &status, 0) != pid)
        return 1;
      alarm(0);
      close(fd[0]);
      failed += !WIFEXITED(status) || WEXITSTATUS(status) ||
                bytes != modes[m].expected_bytes;
    }
    failures += failed;
    if (failed)
      printf("%s: %d of %d processes failed\n", mode, failed, n);
    else
      printf("%s: %d processes ok\n", mode, n);
  }
  return failures != 0;
}

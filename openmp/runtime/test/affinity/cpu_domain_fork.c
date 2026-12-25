// RUN: %libomp-compile -D_GNU_SOURCE && %libomp-run
// RUN: env OMP_PROC_BIND=true %libomp-run
// REQUIRES: linux, affinity, multicpu

// CPU domains work in the parent before and after fork(), and in the child.

#include "cpu_domain.h"
#include <pthread.h>
#include <sys/wait.h>
#include <unistd.h>

static int domain_cpu, bad;

static void region(void *arg) {
  (void)arg;
#pragma omp parallel num_threads(2)
  {
    cpu_set_t s;
    sched_getaffinity(0, sizeof(s), &s);
    if (CPU_COUNT(&s) != 1 || !CPU_ISSET(domain_cpu, &s) ||
        cpu_domain_device_num() != 1) {
#pragma omp atomic write
      bad = 1;
    }
  }
}

static void *device_root(void *arg) {
  (void)arg;
  if (cpu_domain_enter(1, &domain_cpu, 1, NULL) != 0 ||
      cpu_domain_run(region, 0) != 0)
    bad = 1;
  return 0;
}

static int run(void) {
  pthread_t t;
  int host = 0;
  bad = 0;
  cpu_domain_prepare();
  pthread_create(&t, 0, device_root, 0);
  pthread_join(t, 0);
#pragma omp parallel num_threads(2) reduction(+ : host)
  host += cpu_domain_device_num() == -1;
  return bad || host != 2;
}

int main(void) {
  domain_cpu = last_cpu();
  if (run())
    return EXIT_FAILURE;
  pid_t pid = fork();
  if (pid == 0)
    _exit(run() ? 3 : 0);
  int status;
  waitpid(pid, &status, 0);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || run())
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

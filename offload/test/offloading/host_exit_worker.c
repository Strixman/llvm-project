// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic | %fcheck-generic

// An exiting worker cannot wait for the launcher at its own barrier.
// The task case also keeps the primary in the image during shutdown. However
// the process ends, the file that registers libomp for it must not stay behind.

// CHECK: worker: exit status 3
// CHECK: task: exit status 3
// CHECK: helper: exit status 3

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int child(const char *mode) {
  if (!strcmp(mode, "helper")) {
#pragma omp target nowait
    exit(3);
#pragma omp taskwait
    return 2;
  }
  int task = !strcmp(mode, "task");
#pragma omp target firstprivate(task)
  {
#pragma omp parallel num_threads(2)
    if (!task) {
      if (omp_get_thread_num() == 1)
        exit(3);
    } else {
#pragma omp single
      {
#pragma omp task
        exit(3);
        usleep(100000);
      }
    }
  }
  return 1;
}

int main(int argc, char **argv) {
  if (argc > 1)
    return child(argv[1]);
  const char *modes[] = {"worker", "task", "helper"};
  for (int m = 0; m < 3; ++m) {
    fflush(NULL);
    pid_t pid = fork();
    if (!pid) {
      execl("/proc/self/exe", argv[0], modes[m], (char *)NULL);
      _exit(1);
    }
    int status;
    // A hang shows as the parent being killed by this alarm.
    alarm(60);
    if (pid < 0 || waitpid(pid, &status, 0) != pid)
      return 1;
    alarm(0);
    char shm[64];
    snprintf(shm, sizeof(shm), "/dev/shm/__KMP_REGISTERED_LIB_%d_%d", (int)pid,
             (int)getuid());
    if (!access(shm, F_OK)) {
      unlink(shm);
      printf("%s: left %s\n", modes[m], shm);
      return 1;
    }
    printf("%s: exit status %d\n", modes[m],
           WIFEXITED(status) ? WEXITSTATUS(status) : -1);
  }
  return 0;
}

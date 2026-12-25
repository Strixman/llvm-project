// REQUIRES: host || riscv64-unknown-linux-gnu
// REQUIRES: host-at-least-4-cpus
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --implicit-check-not=error

// exit() called inside a group region, on the root or on a worker, ends the
// process with that status without hanging: shutdown neither joins a root
// nor waits for a region from a thread of a group. Unloading the image the
// region still holds is skipped silently at exit, with no error. The file that
// registers libomp for the process does not stay behind either.

// CHECK: root: exit status 3
// CHECK: worker: exit status 3
// CHECK: async-root: exit status 3
// CHECK: async-worker: exit status 3

#include "groups.h"
#include <sys/wait.h>

int main(int argc, char **argv) {
  if (argc > 1) {
    groups_setup(argv);
    int on_worker = strstr(argv[1], "worker") != NULL;
    int d = groups_device(0);
    if (strstr(argv[1], "async")) {
#pragma omp target device(d) nowait firstprivate(on_worker)
      {
#pragma omp parallel num_threads(2)
        if (omp_get_thread_num() == on_worker)
          exit(3);
      }
#pragma omp taskwait
      return 0;
    }
#pragma omp target device(d) firstprivate(on_worker)
    {
#pragma omp parallel num_threads(2)
      if (omp_get_thread_num() == on_worker)
        exit(3);
    }
    return 0;
  }
  const char *modes[] = {"root", "worker", "async-root", "async-worker"};
  for (int m = 0; m < 4; ++m) {
    fflush(NULL);
    pid_t pid = fork();
    GROUPS_CHECK(pid >= 0);
    if (!pid) {
      char *args[] = {argv[0], (char *)modes[m], NULL};
      execv("/proc/self/exe", args);
      _exit(1);
    }
    int status;
    // A hang shows as the parent being killed by this alarm.
    alarm(60);
    GROUPS_CHECK(waitpid(pid, &status, 0) == pid);
    alarm(0);
    char shm[64];
    snprintf(shm, sizeof(shm), "/dev/shm/__KMP_REGISTERED_LIB_%d_%d", (int)pid,
             (int)getuid());
    GROUPS_CHECK(access(shm, F_OK));
    printf("%s: exit status %d\n", modes[m],
           WIFEXITED(status) ? WEXITSTATUS(status) : -1);
  }
  return 0;
}

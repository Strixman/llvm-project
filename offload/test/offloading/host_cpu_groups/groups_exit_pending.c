// REQUIRES: host || riscv64-unknown-linux-gnu
// REQUIRES: host-at-least-4-cpus
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --implicit-check-not=error

// The program ends while target tasks nobody waited for are running, queued on
// two groups or not started. All of them complete. No helper thread touches a
// queue that shutdown released.

// CHECK: tasks 1: 40 processes ok
// CHECK: tasks 4: 40 processes ok
// CHECK: tasks 32: 40 processes ok

#include "groups.h"
#include <sys/wait.h>

static int out[32];

static void child(int tasks, int us) {
  for (int i = 0; i < tasks; ++i) {
    int d = groups_device(i & 1);
#pragma omp target nowait device(d) map(from : out[i : 1]) firstprivate(i, us)
    {
      usleep(us);
      out[i] = i + 1;
    }
  }
  // Return in the middle of the work, at a different point in each process.
  usleep(getpid() % 4000);
}

int main(int argc, char **argv) {
  if (argc > 1) {
    groups_setup(argv);
    child(atoi(argv[1]), atoi(argv[2]));
    return 0;
  }
  const char *modes[][2] = {{"1", "2000"}, {"4", "1000"}, {"32", "100"}};
  for (int m = 0; m < 3; ++m) {
    int failed = 0;
    for (int i = 0; i < 40; ++i) {
      fflush(NULL);
      pid_t pid = fork();
      GROUPS_CHECK(pid >= 0);
      if (!pid) {
        char *args[] = {argv[0], (char *)modes[m][0], (char *)modes[m][1],
                        NULL};
        execv("/proc/self/exe", args);
        _exit(1);
      }
      int status;
      // A hang shows as the parent being killed by this alarm.
      alarm(60);
      GROUPS_CHECK(waitpid(pid, &status, 0) == pid);
      alarm(0);
      failed += !WIFEXITED(status) || WEXITSTATUS(status);
    }
    printf("tasks %s: 40 processes %s\n", modes[m][0],
           failed ? "failed" : "ok");
  }
  return 0;
}

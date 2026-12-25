// REQUIRES: host || riscv64-unknown-linux-gnu
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic 2>&1 | %fcheck-generic

// After fork() group devices refuse in the child until it calls exec, before
// touching any lock; the parent continues, and a child that executes itself
// can use the groups.

// CHECK: parent before fork 1
// CHECK: CPU-group devices are not available in a child process before exec
// CHECK: child refused
// CHECK: exec child 1
// CHECK: exec child exited 0
// CHECK: child exit status 0
// CHECK: parent after fork 1

#include "groups.h"
#include <signal.h>
#include <sys/wait.h>

static int launch(int d) {
  int on = 0;
#pragma omp target device(d) map(from : on)
  on = !omp_is_initial_device() && omp_get_device_num() == d;
  return on;
}

int main(int argc, char **argv) {
  groups_setup(argv);
  int d = groups_device(0);
  if (argc > 1 && !strcmp(argv[1], "exec")) {
    printf("exec child %d\n", launch(d));
    return 0;
  }
  printf("parent before fork %d\n", launch(d));
  fflush(NULL);
  pid_t pid = fork();
  GROUPS_CHECK(pid >= 0);
  if (!pid) {
    launch(d); // refused: fatal under the default (mandatory) policy
    _exit(0);
  }
  int status;
  GROUPS_CHECK(waitpid(pid, &status, 0) == pid);
  if (WIFSIGNALED(status) || (WIFEXITED(status) && WEXITSTATUS(status)))
    printf("child refused\n");
  fflush(NULL);
  pid = fork();
  GROUPS_CHECK(pid >= 0);
  if (!pid) {
    char *args[] = {argv[0], "exec", NULL};
    execv("/proc/self/exe", args);
    _exit(1);
  }
  GROUPS_CHECK(waitpid(pid, &status, 0) == pid);
  printf("exec child exited %d\n",
         WIFEXITED(status) ? WEXITSTATUS(status) : -1);
  // A child may also end with exit(), which runs the inherited exit handlers.
  fflush(NULL);
  pid = fork();
  GROUPS_CHECK(pid >= 0);
  if (pid == 0) {
    alarm(30); // a hang in an exit handler must fail, not time out the suite
    exit(0);
  }
  int exit_status = -1;
  GROUPS_CHECK(waitpid(pid, &exit_status, 0) == pid);
  printf("child exit status %d\n", exit_status);
  printf("parent after fork %d\n", launch(d));
  return 0;
}

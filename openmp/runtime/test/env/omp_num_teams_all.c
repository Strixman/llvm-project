// RUN: %libomp-compile
// RUN: env -u OMP_NUM_TEAMS -u OMP_TEAMS_THREAD_LIMIT OMP_NUM_TEAMS_ALL=4 \
// RUN:   OMP_TEAMS_THREAD_LIMIT_ALL=3 %libomp-run 4 3
// RUN: env OMP_NUM_TEAMS=2 OMP_NUM_TEAMS_ALL=4 OMP_TEAMS_THREAD_LIMIT_DEV=5 \
// RUN:   env -u OMP_TEAMS_THREAD_LIMIT %libomp-run 2 0
//
// _ALL sets the host's nteams-var and teams-thread-limit-var unless the
// unsuffixed variable is set; _DEV never reaches the host.

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
  int teams = atoi(argv[1]), limit = atoi(argv[2]);
  if (omp_get_max_teams() != teams || omp_get_teams_thread_limit() != limit) {
    fprintf(stderr, "FAIL: teams %d limit %d, expected %d %d\n",
            omp_get_max_teams(), omp_get_teams_thread_limit(), teams, limit);
    return 1;
  }
  printf("passed\n");
  return 0;
}

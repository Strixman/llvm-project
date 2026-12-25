// RUN: %libomp-compile -D_GNU_SOURCE
// RUN: env OMP_NUM_TEAMS=3 OMP_TEAMS_THREAD_LIMIT=1 %libomp-run 3 1 0 0 0 0
// RUN: env -u OMP_NUM_TEAMS -u OMP_TEAMS_THREAD_LIMIT \
// RUN:   OMP_NUM_TEAMS_DEV_1=2 OMP_NUM_TEAMS_DEV=5 \
// RUN:   OMP_TEAMS_THREAD_LIMIT_ALL=1 %libomp-run 0 1 2 1 5 1
// REQUIRES: linux, affinity

// nteams-var and teams-thread-limit-var have device scope. A CPU-group
// device takes them from the _DEV_<n>, _DEV or _ALL variables, never from
// the host's unsuffixed ones; host setters never reach a device, a device's
// setters reach only that device and last across its regions, and a device
// started again after a hard pause starts from its environment values.
// Arguments: host teams and limit, then device 1's, then device 2's.

#include "cpu_domain.h"
#include <pthread.h>

static int cpu, want[6];
static pthread_barrier_t step;
static int teams, limit, executed;

static void read_icvs(void *unused) {
  teams = omp_get_max_teams();
  limit = omp_get_teams_thread_limit();
  executed = 0;
#pragma omp teams
  {
    if (omp_get_team_num() == 0)
      executed = omp_get_num_teams();
  }
}
static void set_icvs(void *unused) {
  omp_set_num_teams(2);
  omp_set_teams_thread_limit(1);
}
static void expect(int dev, int t, int l, const char *when) {
  if (cpu_domain_run(read_icvs, NULL))
    abort();
  printf("device %d %s: teams %d limit %d executed %d\n", dev, when, teams,
         limit, executed);
  CHECK(teams == t && limit == l, "wrong device teams ICVs");
  if (t <= 2) // more teams than CPUs may be cut down
    CHECK(executed == (t > 0 ? t : 1), "teams construct used other values");
}

static void *device1(void *restart) {
  CHECK(cpu_domain_enter(1, &cpu, 1, NULL) == 0, "enter 1");
  expect(1, want[2], want[3], "at entry");
  if (restart)
    return NULL;
  pthread_barrier_wait(&step); // the host changes its own values
  pthread_barrier_wait(&step);
  expect(1, want[2], want[3], "after host setters");
  if (cpu_domain_run(set_icvs, NULL))
    abort();
  expect(1, 2, 1, "after device setters");
  pthread_barrier_wait(&step); // device 2 starts and checks
  pthread_barrier_wait(&step);
  return NULL;
}
static void *device2(void *unused) {
  CHECK(cpu_domain_enter(2, &cpu, 1, NULL) == 0, "enter 2");
  expect(2, want[4], want[5], "beside device 1");
  return NULL;
}

int main(int argc, char **argv) {
  if (argc != 7)
    return 2;
  for (int i = 0; i < 6; ++i)
    want[i] = atoi(argv[i + 1]);
  cpu = last_cpu();
  CHECK(omp_get_max_teams() == want[0] &&
            omp_get_teams_thread_limit() == want[1],
        "wrong host values");
  pthread_t t, u;
  if (cpu_domain_prepare() || pthread_barrier_init(&step, NULL, 2) ||
      pthread_create(&t, NULL, device1, NULL))
    abort();
  pthread_barrier_wait(&step);
  omp_set_num_teams(7);
  omp_set_teams_thread_limit(3);
  pthread_barrier_wait(&step);
  pthread_barrier_wait(&step);
  if (pthread_create(&u, NULL, device2, NULL) || pthread_join(u, NULL))
    abort();
  CHECK(omp_get_max_teams() == 7 && omp_get_teams_thread_limit() == 3,
        "a device changed the host's values");
  pthread_barrier_wait(&step);
  if (pthread_join(t, NULL))
    abort();

  // Restart the runtime: device 1 starts from its environment values again,
  // not from its own setters or from the host's.
  CHECK(omp_pause_resource_all(omp_pause_hard) == 0, "hard pause refused");
  if (cpu_domain_prepare() || pthread_create(&t, NULL, device1, &t) ||
      pthread_join(t, NULL))
    abort();
  pthread_barrier_destroy(&step);
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

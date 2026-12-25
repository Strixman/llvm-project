// RUN: %libomp-compile -D_GNU_SOURCE && env OMP_NUM_THREADS_DEV_1=2 %libomp-run
// RUN: env OMP_NUM_THREADS_DEV_1=2 OMP_PROC_BIND=true %libomp-run
// REQUIRES: linux, affinity, multicpu

// Each region run through the CPU-domain run entry starts from the same
// initial-task state, and waits for the tasks it created.

#include "cpu_domain.h"
#include <pthread.h>
#include <unistd.h>

static int domain_cpu;
static omp_event_handle_t event;
static int event_ready, fulfilled; // accessed with __atomic builtins

static void change_everything(void *arg) {
  (void)arg;
  omp_set_num_threads(1);
  omp_set_dynamic(1);
  omp_set_max_active_levels(3);
  omp_set_schedule(omp_sched_static, 7);
  omp_set_default_device(5);
  omp_set_default_allocator(omp_high_bw_mem_alloc);
#pragma omp parallel
  {
  }
}

static void check_initial(void *arg) {
  (void)arg;
  omp_sched_t kind;
  int chunk, team = 0;
  omp_get_schedule(&kind, &chunk);
  CHECK(omp_get_max_threads() == 2, "nthreads leaked");
  CHECK(!omp_get_dynamic(), "dynamic leaked");
  CHECK(omp_get_max_active_levels() != 3, "max-active-levels leaked");
  CHECK(chunk != 7, "schedule leaked");
  CHECK(omp_get_default_device() != 5, "default device leaked");
  CHECK(omp_get_default_allocator() != omp_high_bw_mem_alloc,
        "default allocator leaked");
#pragma omp parallel
#pragma omp single
  team = omp_get_num_threads();
  CHECK(team == 2, "team size leaked");
}

static void detached_task(void *arg) {
  (void)arg;
#pragma omp task detach(event)
  {
  }
  // Publish the event only after the task construct has set it.
  __atomic_store_n(&event_ready, 1, __ATOMIC_RELEASE);
}

static void *fulfill_later(void *arg) {
  (void)arg;
  while (!__atomic_load_n(&event_ready, __ATOMIC_ACQUIRE))
    usleep(1000);
  usleep(100000); // give run a chance to return early if it were wrong
  __atomic_store_n(&fulfilled, 1, __ATOMIC_RELEASE);
  omp_fulfill_event(event);
  return 0;
}

static void *device_root(void *arg) {
  (void)arg;
  if (cpu_domain_enter(1, &domain_cpu, 1, NULL) != 0)
    abort();
  CHECK(cpu_domain_run(check_initial, 0) == 0, "run failed");
  CHECK(cpu_domain_run(change_everything, 0) == 0, "run failed");
  CHECK(cpu_domain_run(check_initial, 0) == 0, "run failed");
  CHECK(cpu_domain_run(check_initial, 0) == 0, "run failed");
  pthread_t t;
  if (pthread_create(&t, 0, fulfill_later, 0) != 0)
    abort();
  CHECK(cpu_domain_run(detached_task, 0) == 0, "run failed");
  CHECK(__atomic_load_n(&fulfilled, __ATOMIC_ACQUIRE),
        "region returned before its detached task completed");
  pthread_join(t, 0);
  return 0;
}

int main(void) {
  pthread_t t;
  domain_cpu = last_cpu();
  if (cpu_domain_prepare() != 0 || pthread_create(&t, 0, device_root, 0) != 0)
    abort();
  pthread_join(t, 0);
  if (failures)
    return EXIT_FAILURE;
  printf("passed\n");
  return EXIT_SUCCESS;
}

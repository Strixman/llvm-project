// RUN: %libomp-compile && env KMP_BLOCKTIME=0 %libomp-run
// REQUIRES: linux

// A signal that interrupts an idle hidden helper thread is not an error.

#include <omp.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int (*entry_t)(int, void *);
void *__kmpc_omp_target_task_alloc(void *, int, int, size_t, size_t, entry_t,
                                   int64_t);
int __kmpc_omp_task(void *, int, void *);
int __kmpc_omp_taskwait(void *, int);
int __kmpc_global_thread_num(void *);

#define MAX_HELPERS 64
static pthread_t helpers[MAX_HELPERS];
static int num_helpers;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static volatile int ran_on;
static volatile sig_atomic_t hits;

static int body(int gtid, void *task) {
  pthread_t self = pthread_self();
  pthread_mutex_lock(&lock);
  int known = 0;
  for (int i = 0; i < num_helpers; ++i)
    known |= pthread_equal(helpers[i], self);
  if (!known && num_helpers < MAX_HELPERS)
    helpers[num_helpers++] = self;
  pthread_mutex_unlock(&lock);
  ran_on = gtid;
  return 0;
}

static int hidden_task(void) {
  int gtid = __kmpc_global_thread_num(NULL);
  void *t = __kmpc_omp_target_task_alloc(NULL, gtid, 1, 64, 0, body, -1);
  ran_on = -1;
  __kmpc_omp_task(NULL, gtid, t);
  __kmpc_omp_taskwait(NULL, gtid);
  return ran_on;
}

static void on_signal(int sig) { ++hits; }

static void pause_ms(int ms) {
  struct timespec ts = {0, ms * 1000000L};
  nanosleep(&ts, NULL);
}

int main(void) {
  struct sigaction sa;
  memset(&sa, 0, sizeof(sa));
  sa.sa_handler = on_signal; // no SA_RESTART: interrupted waits see EINTR
  sigaction(SIGUSR1, &sa, NULL);
  int failures = 0;
  for (int i = 0; i < 50; ++i) // learn which threads run hidden tasks
    if (hidden_task() <= 0)
      ++failures;
  for (int round = 0; round < 50; ++round) {
    pause_ms(5); // let the helpers go to sleep
    pthread_mutex_lock(&lock);
    for (int i = 0; i < num_helpers; ++i)
      pthread_kill(helpers[i], SIGUSR1);
    pthread_mutex_unlock(&lock);
    pause_ms(1);
    if (hidden_task() <= 0)
      ++failures;
  }
  if (failures || num_helpers == 0 || hits == 0) {
    fprintf(stderr, "error: failures=%d helpers=%d hits=%d\n", failures,
            num_helpers, (int)hits);
    return EXIT_FAILURE;
  }
  printf("passed\n");
  return EXIT_SUCCESS;
}

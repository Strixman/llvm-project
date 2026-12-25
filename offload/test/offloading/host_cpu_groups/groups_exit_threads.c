// REQUIRES: host || riscv64-unknown-linux-gnu
// REQUIRES: host-at-least-4-cpus
// RUN: %libomptarget-compile-generic
// RUN: %libomptarget-run-generic 2>&1 \
// RUN:   | %fcheck-generic --implicit-check-not=error

// host_exit_pending.c on a CPU group.

// CHECK: pending: 20 processes ok
// CHECK: handler: 20 processes ok
// CHECK: endless: 5 processes ok
// CHECK: launching: 20 processes ok
// CHECK: routines: 20 processes ok
// CHECK: startup: 40 processes ok

#include "groups.h"
#define USE_GROUPS
#include "../host_exit_pending.c"

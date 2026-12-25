# OpenMP 21.0.0 Release Notes

:::{warning}
These are in-progress notes for the upcoming LLVM 19.0.0 release.
Release notes for previous releases can be found on
[the Download Page](https://releases.llvm.org/download.html).
:::

## Introduction

This document contains the release notes for the OpenMP runtime, release 19.0.0.
Here we describe the status of OpenMP, including major improvements
from the previous release. All OpenMP releases may be downloaded
from the [LLVM releases web site](https://llvm.org/releases/).

## Non-comprehensive list of changes in this release

- Removed the standalone build mode. It is redundant with the runtimes default
  build.

- `LIBOMPTARGET_INFO` and offloading error messages now report the full path to
  the source file instead of only the base filename

- Hidden helper threads now stay alive when a sibling root thread exits, and
  are stopped and joined only at runtime teardown; a hard pause and a later
  restart reset their synchronization state. A signal that interrupts an idle
  hidden helper no longer aborts the program ("Function sem_wait failed"): the
  wait is retried, as are spurious wake-ups.

- Task memory freed by another thread (a worker or a hidden helper) now goes
  back to the thread that allocated it before that thread exits. Previously a
  short-lived root thread could exit while such a free was still batched, and
  the batch was later returned into freed memory.

- A thread that ends, or a program that exits, without waiting for its `target
  nowait` regions no longer hangs if one of them depends on a host task, or if
  it was handed to a hidden helper that had just become idle.

- `target nowait` no longer crashes if other threads create or enlarge teams
  while the first such region starts the hidden helper threads.

- A program that ends while `target nowait` regions are pending completes them
  before the offload runtime shuts down. Previously they could crash.

- `omp_target_memcpy_async` no longer keeps a thread waiting for the device: its
  task completes once the copy does, as that of a `target nowait` region.
  `omp_target_memcpy` now returns an error if the device fails to copy after it
  accepted the copy.

- A program with `OMP_CANCELLATION=true` no longer hangs if a taskgroup is
  cancelled while the device still executes one of its `target nowait` regions.

- A child process no longer hangs at exit if its parent had used `target nowait`
  before `fork()`, and it can use `target nowait` itself.

- A thread that loads or unloads a library with target regions no longer
  deadlocks with one that executes its first target region on a host device.

- `LIBOMPTARGET_HOST_ZERO_COPY=true` lets the devices of the host plugin use
  mapped data in place instead of copying it.

- On Linux systems whose core numbers restart in each cluster, cores of different
  clusters are no longer taken for hardware threads of one core.

### Device Runtime

- Changed the OpenMP DeviceRTL to use 'generic' IR. The
  `LIBOMPTARGET_DEVICE_ARCHITECTURES` CMake argument is now unused and will
  always build support for AMDGPU and NVPTX targets.
- Updated the offloading entry format but retained backwards compatibility with
  the old format.
- The LLVM_ENABLE_PROJECTS=openmp build mode has been removed.


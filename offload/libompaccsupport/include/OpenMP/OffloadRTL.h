//===-------- OffloadRTL.h ---------------------------------------- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Contains OpenMP specific PluginManager state.
//
//===----------------------------------------------------------------------===//

#ifndef OMPTARGET_OPENMP_OFFLOADRTL_H
#define OMPTARGET_OPENMP_OFFLOADRTL_H

#include "OpenMP/InteropAPI.h"
#include "PluginManager.h"

#include <atomic>

namespace llvm::omp::target {
class OmpPluginManager : public PluginManager {
public:
  /// Table of cached implicit interop objects.
  InteropTblTy InteropTbl;
};
} // namespace llvm::omp::target

extern llvm::omp::target::OmpPluginManager *PM;

/// Hold runtime state through a target operation, including the final tool
/// callback and destruction of the async queue. Check admission before using
/// PM.
class TargetRuntimeUse {
public:
  enum class Kind {
    Operation, ///< A launch, transfer or blocking wait.
    Routine,   ///< Device API call, including synchronous tool callbacks.
    Poll,      ///< A completion query. It never blocks.
  };

private:
  const Kind K;
  bool Active = false;
  bool Counted = false;

public:
  explicit TargetRuntimeUse(Kind K = Kind::Operation);
  ~TargetRuntimeUse();
  explicit operator bool() const { return Active; }
  TargetRuntimeUse(const TargetRuntimeUse &) = delete;
  TargetRuntimeUse &operator=(const TargetRuntimeUse &) = delete;
};

/// True once shutdown has completed all work submitted to the devices. Handles
/// of target tasks can then be dropped, but no longer queried.
bool targetWorkFinished();

/// True once shutdown has started and new target operations are refused.
bool targetShuttingDown();

/// Last device count while shutdown drains accepted work, zero afterwards.
int drainingDeviceCount();

/// True when another thread is ending the process with work still in flight.
bool targetProcessExiting();

/// A synchronous callback during initialization or finalization can query PM
/// on the thread that owns it, even with admission closed.
class TargetRoutineUse : public TargetRuntimeUse {
public:
  TargetRoutineUse() : TargetRuntimeUse(Kind::Routine) {}
};

/// Initialize the plugin manager and OpenMP runtime.
void initRuntime();

/// Close admission before removing the final library's translation tables.
void unregisterLibrary(__tgt_bin_desc *Desc);

/// Deinitialize the plugin and delete it.
void deinitRuntime();

#endif // OMPTARGET_OPENMP_OFFLOADRTL_H

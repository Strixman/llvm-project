//===-- AsyncInfo.cpp -----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "omptarget.h"

#include "Shared/Debug.h"
#include "device.h"

#include <cassert>
#include <cstdint>

using namespace llvm::omp::target::debug;

AsyncInfoTy::AsyncInfoTy(DeviceTy &Device, SyncTy SyncType)
    : Device(Device), SyncType(SyncType) {}

void AsyncInfoTy::createQueue() {
  assert(!Queue && "Queue already created");
  if (auto Res = olCreateQueue(Device.Context, Device.DeviceHandle, &Queue)) {
    REPORT() << "Failed to create queue for device " << Device.DeviceID << ": "
             << Res->Details;
    Queue = nullptr;
  }
}

AsyncInfoTy::~AsyncInfoTy() {
  (void)synchronize();
  if (ol_queue_handle_t Q = getQueueIfCreated()) {
    if (auto Res = olDestroyQueue(Q))
      REPORT() << "Failed to destroy queue " << Q << ": " << Res->Details;
  }
}

int AsyncInfoTy::synchronize() {
  // A successful blocking wait already establishes completion. Only a
  // non-blocking query needs to report whether work is still in flight.
  bool Complete = true;
  int Result = SyncType == SyncTy::BLOCKING
                   ? Device.synchronize(*this)
                   : Device.queryAsync(*this, Complete);
  if (Result != OFFLOAD_SUCCESS || !Complete)
    return Result;
  ODBG(ODT_DataTransfer) << "Synchronization complete, running post-processing";
  return PostProcessingFunctions.empty() ? OFFLOAD_SUCCESS
                                         : runPostProcessing();
}

void *&AsyncInfoTy::getVoidPtrLocation() {
  return BufferLocations.emplace_front(nullptr);
}

bool AsyncInfoTy::isDone() const { return isQueueEmpty(); }

int32_t AsyncInfoTy::runPostProcessing() {
  size_t Size = PostProcessingFunctions.size();
  for (size_t I = 0; I < Size; ++I) {
    const int Result = PostProcessingFunctions[I]();
    if (Result != OFFLOAD_SUCCESS)
      return Result;
  }

  // Clear the vector up until the last known function, since post-processing
  // procedures might add new procedures themselves.
  const auto *PrevBegin = PostProcessingFunctions.begin();
  PostProcessingFunctions.erase(PrevBegin, PrevBegin + Size);

  return OFFLOAD_SUCCESS;
}

bool AsyncInfoTy::isQueueEmpty() const {
  bool Complete;
  return Device.queryAsync(*this, Complete) == OFFLOAD_SUCCESS && Complete;
}

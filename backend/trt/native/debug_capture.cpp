// SPDX-License-Identifier: Apache-2.0
//
// Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Adapted from Polygraphy TrtRunner's debug listener. Copy each callback
// before it expires and present debug buffers after ordinary outputs.
#include "session.hpp"
#include <cstdio>

namespace mtc {
using namespace nvinfer1;

void DebugCapture::enable(IExecutionContext &context,
                          const std::vector<std::unique_ptr<Buffer>> &outputs,
                          size_t limit) {
  require(limit <= INT32_MAX, "invalid TensorRT debug tensor limit");
  limit_ = limit;
  if (!limit)
    return;
  for (const auto &output : outputs)
    outputs_.insert(output->name);
  require(context.setDebugListener(this) &&
              context.setAllTensorsDebugState(true),
          "unable to activate the TensorRT debug listener");
}

void DebugCapture::reset() {
  values_.reset(limit_);
  error_[0] = '\0';
  metadata_.clear();
}

void DebugCapture::check() const {
  if (!limit_)
    return;
  std::lock_guard<std::mutex> guard(mutex_);
  if (error_[0])
    throw std::runtime_error(error_);
}

MtcTrtView DebugCapture::metadata() {
  if (!values_.count())
    return {};
  Json entries = Json::array();
  for (size_t i = 0; i < values_.count(); ++i) {
    const auto &item = at(i);
    entries.push_back(
        {{"name", item.name}, {"dtype", item.dtype}, {"shape", item.shape}});
  }
  metadata_ = entries.dump();
  return {metadata_.data(), metadata_.size()};
}

bool DebugCapture::processDebugTensor(const void *addr, TensorLocation location,
                                      DataType type, const Dims &shape,
                                      const char *name,
                                      cudaStream_t stream) noexcept {
  std::lock_guard<std::mutex> guard(mutex_);
  if (error_[0])
    return false;
  try {
    require(name && *name, "empty TensorRT debug tensor name");
    // A regular output has its own binding and can have an I/O type cast.
    if (outputs_.count(name))
      return true;
    require(shape.nbDims >= 0 && shape.nbDims <= Dims::MAX_DIMS,
            "invalid TensorRT debug tensor rank");
    std::vector<int32_t> extents;
    for (int d = 0; d < shape.nbDims; ++d) {
      require(shape.d[d] >= 0 && shape.d[d] <= INT32_MAX,
              "invalid TensorRT debug dimension");
      extents.push_back(static_cast<int32_t>(shape.d[d]));
    }
    auto &data = values_
                     .prepare(name, type_name(type), std::move(extents),
                              component_width(type))
                     .data;
    if (data.empty())
      return true;
    require(addr, "missing TensorRT debug tensor address");
    if (location == TensorLocation::kHOST) {
      cuda_check(cudaStreamSynchronize(stream), "wait for debug tensor");
      std::memcpy(data.data(), addr, data.size());
    } else {
      require(location == TensorLocation::kDEVICE,
              "unknown debug tensor location");
      cuda_check(cudaMemcpyAsync(data.data(), addr, data.size(),
                                 cudaMemcpyDeviceToHost, stream),
                 "receive debug tensor");
      cuda_check(cudaStreamSynchronize(stream), "finish debug tensor download");
    }
    return true;
  } catch (const std::exception &e) {
    std::snprintf(error_, sizeof(error_), "%s", e.what());
  } catch (...) {
    std::snprintf(error_, sizeof(error_),
                  "TensorRT debug tensor capture failed");
  }
  return false;
}
} // namespace mtc

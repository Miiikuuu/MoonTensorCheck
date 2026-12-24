// SPDX-License-Identifier: Apache-2.0
//
// Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Adapted from Polygraphy backend/trt/runner.py. Set a V2 weight budget
// before context creation. Size activation storage after selecting a
// profile and resolving all input shapes.
#include "session.hpp"
#include <limits>

namespace mtc {
using namespace nvinfer1;

namespace {
int64_t resolve_budget(ICudaEngine &engine, const Json &budget, int64_t total) {
  const auto &kind = budget.at("kind");
  if (kind == "disabled")
    return total;
  if (kind == "auto")
    return engine.getWeightStreamingAutomaticBudget();
  if (kind == "percent") {
    const auto percent = budget.at("value").get<double>();
    require(percent >= 0 && percent <= 100,
            "invalid resident weight percentage");
    return percent == 100 ? total
                          : static_cast<int64_t>((percent / 100.0) * total);
  }
  require(kind == "bytes", "unknown TensorRT weight streaming budget");
  const double bytes = budget.at("value");
  require(bytes >= 0 && bytes <= 9007199254740991.0 &&
              bytes == static_cast<int64_t>(bytes),
          "invalid TensorRT weight budget");
  return static_cast<int64_t>(bytes);
}
} // namespace

Json configure_weights(ICudaEngine &engine, const Json &options) {
  const int64_t total = engine.getStreamableWeightsSize();
  require(total >= 0, "cannot query TensorRT streamable weights");
  if (options.contains("weight_streaming_budget") &&
      !options.at("weight_streaming_budget").is_null()) {
    require(total > 0, "no streamable weights, build a strongly typed engine "
                       "with --weight-streaming");
    const auto requested =
        resolve_budget(engine, options.at("weight_streaming_budget"), total);
    require(requested >= 0 && requested <= total,
            "weight streaming budget exceeds streamable weights");
    require(engine.setWeightStreamingBudgetV2(requested) &&
                engine.getWeightStreamingBudgetV2() == requested,
            "TensorRT did not accept the requested weight streaming budget");
  }
  const auto budget = total ? engine.getWeightStreamingBudgetV2() : 0;
  const auto scratch = total ? engine.getWeightStreamingScratchMemorySize() : 0;
  require(budget >= 0 && scratch >= 0,
          "invalid TensorRT weight streaming metadata");
  return {{"streamable_bytes", total},
          {"resident_bytes", budget},
          {"scratch_bytes", scratch},
          {"enabled", budget < total}};
}

ActivationMemory::~ActivationMemory() {
  if (buffer_)
    cudaFree(buffer_);
}

void ActivationMemory::configure(const ICudaEngine &engine, int profile,
                                 const Json &cfg) {
  strategy_ = cfg.value("allocation_strategy", "static");
  require(strategy_ == "static" || strategy_ == "profile" ||
              strategy_ == "runtime",
          "unsupported TensorRT allocation strategy");
  const int64_t total = engine.getDeviceMemorySizeV2();
  const int64_t selected = engine.getDeviceMemorySizeForProfileV2(profile);
  require(total >= 0 && selected >= 0, "invalid TensorRT context memory size");
  static_bytes_ = static_cast<size_t>(total);
  profile_bytes_ = static_cast<size_t>(selected);
}

ExecutionContextAllocationStrategy ActivationMemory::policy() const {
  return strategy_ == "static"
             ? ExecutionContextAllocationStrategy::kSTATIC
             : ExecutionContextAllocationStrategy::kUSER_MANAGED;
}

void ActivationMemory::prepare(IExecutionContext &context) {
  if (strategy_ == "static")
    return;
  size_t bytes = profile_bytes_;
  if (strategy_ == "runtime") {
    bytes = context.updateDeviceMemorySizeForShapes();
    // Zero can also indicate an unsupported dynamic specialization.
    // Keep a valid profile-sized binding if the engine needs workspace.
    fallback_ = bytes == 0 && profile_bytes_ != 0;
    if (fallback_)
      bytes = profile_bytes_;
  }
  require(bytes <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
          "TensorRT activation size is out of range");
  if (bytes > reserved_) {
    // Session::run synchronizes the previous enqueue, including the error
    // path. Release the old block before growing so the two do not coexist.
    if (buffer_) {
      cuda_check(cudaFree(buffer_), "free smaller activation buffer");
      buffer_ = nullptr;
      reserved_ = 0;
    }
    cuda_check(cudaMalloc(&buffer_, bytes), "allocate TensorRT activations");
    reserved_ = bytes;
    ++allocations_;
  }
  required_ = bytes;
  context.setDeviceMemoryV2(buffer_, static_cast<int64_t>(reserved_));
}

Json ActivationMemory::stats(bool active) const {
  const bool managed = strategy_ != "static";
  const auto sdk_bytes = active ? static_bytes_ : 0;
  return {{"strategy", strategy_},
          {"context_active", active},
          {"static_bytes", static_bytes_},
          {"profile_bytes", profile_bytes_},
          {"profile_fallback", fallback_},
          {"required_bytes", managed ? required_ : sdk_bytes},
          {"reserved_bytes", managed ? reserved_ : sdk_bytes},
          {"managed_allocations", allocations_}};
}
} // namespace mtc

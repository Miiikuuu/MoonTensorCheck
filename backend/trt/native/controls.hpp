// SPDX-License-Identifier: Apache-2.0
// Keep the SDK calls and readback checks together. A recording config can
// verify the same dispatch without creating a CUDA context.
#pragma once

#include "session.hpp"

namespace mtc {
inline nvinfer1::TacticSource tactic_source(const std::string &name) {
  using Source = nvinfer1::TacticSource;
  if (name == "CUBLAS")
    return Source::kCUBLAS;
  if (name == "CUBLAS_LT")
    return Source::kCUBLAS_LT;
  if (name == "CUDNN")
    return Source::kCUDNN;
  if (name == "EDGE_MASK_CONVOLUTIONS")
    return Source::kEDGE_MASK_CONVOLUTIONS;
  if (name == "JIT_CONVOLUTIONS")
    return Source::kJIT_CONVOLUTIONS;
  throw std::runtime_error("unknown TensorRT tactic source: " + name);
}

inline nvinfer1::HardwareCompatibilityLevel
hardware_level(const std::string &name) {
  using Level = nvinfer1::HardwareCompatibilityLevel;
  if (name == "NONE")
    return Level::kNONE;
  if (name == "AMPERE_PLUS")
    return Level::kAMPERE_PLUS;
  if (name == "SAME_COMPUTE_CAPABILITY")
    return Level::kSAME_COMPUTE_CAPABILITY;
  throw std::runtime_error("unknown hardware compatibility level: " + name);
}

inline nvinfer1::TilingOptimizationLevel tiling_level(const std::string &name) {
  using Level = nvinfer1::TilingOptimizationLevel;
  if (name == "NONE")
    return Level::kNONE;
  if (name == "FAST")
    return Level::kFAST;
  if (name == "MODERATE")
    return Level::kMODERATE;
  if (name == "FULL")
    return Level::kFULL;
  throw std::runtime_error("unknown tiling optimization level: " + name);
}

template <typename Config>
void apply_builder_controls(Config &config, const Json &controls) {
  using Flag = nvinfer1::BuilderFlag;
  if (controls.contains("hardware_compatibility_level")) {
    const auto level =
        hardware_level(controls.at("hardware_compatibility_level"));
    config.setHardwareCompatibilityLevel(level);
    require(config.getHardwareCompatibilityLevel() == level,
            "TensorRT rejected hardware compatibility level");
  }
  if (controls.contains("max_aux_streams")) {
    const int32_t limit = controls.at("max_aux_streams");
    require(limit >= 0, "negative TensorRT auxiliary stream limit");
    config.setMaxAuxStreams(limit);
    require(config.getMaxAuxStreams() == limit,
            "TensorRT rejected auxiliary stream limit");
  }
  if (controls.contains("tactic_sources")) {
    nvinfer1::TacticSources mask = 0;
    for (const auto &name : controls.at("tactic_sources"))
      mask |= 1U << static_cast<uint32_t>(tactic_source(name));
    require(config.setTacticSources(mask) && config.getTacticSources() == mask,
            "TensorRT rejected tactic sources");
  }
  if (controls.contains("tiling_optimization_level")) {
    const auto level = tiling_level(controls.at("tiling_optimization_level"));
    require(config.setTilingOptimizationLevel(level) &&
                config.getTilingOptimizationLevel() == level,
            "TensorRT rejected tiling optimization level");
  }
  const auto enable = [&](const char *key, Flag flag) {
    if (controls.at(key).get<bool>()) {
      config.setFlag(flag);
      require(config.getFlag(flag), std::string("TensorRT rejected ") + key);
    }
  };
  enable("fp8", Flag::kFP8);
  enable("direct_io", Flag::kDIRECT_IO);
  enable("exclude_lean_runtime", Flag::kEXCLUDE_LEAN_RUNTIME);
  enable("error_on_timing_cache_miss", Flag::kERROR_ON_TIMING_CACHE_MISS);
  enable("disable_compilation_cache", Flag::kDISABLE_COMPILATION_CACHE);
}
} // namespace mtc

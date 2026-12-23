// SPDX-License-Identifier: Apache-2.0
// Explicit-batch INT8 calibration callbacks for the optional TensorRT 10 SDK.
// The model owner lends packed bytes for one synchronous build.
#pragma once
#include "session.hpp"
#include <map>

namespace mtc {
class Calibration {
  struct Binding {
    size_t slot{};
    size_t bytes{};
    void *device{};
    Binding() = default;
    Binding(const Binding &) = delete;
    ~Binding() {
      if (device)
        cudaFree(device);
    }
  };

  const MtcTrtViews samples_;
  const size_t batches_;
  std::map<std::string, Binding> inputs_;
  size_t cursor_{};
  Bytes &cache_;
  char error_[512]{};
  bool reused_{};
  std::unique_ptr<nvinfer1::IInt8Calibrator> callback_;

  void validate_cache(const Json &spec,
                      const nvinfer1::INetworkDefinition &net);
  bool next(void **bindings, const char **names, int count);
  void fail(const char *message) noexcept;

public:
  Calibration(const Json &spec, MtcTrtViews samples, Bytes &cache,
              nvinfer1::INetworkDefinition &network,
              const nvinfer1::IOptimizationProfile *profile);
  Calibration(const Calibration &) = delete;
  nvinfer1::IInt8Calibrator *callback() const { return callback_.get(); }
  bool batch(void **bindings, const char **names, int count) noexcept;
  const void *read(size_t &length) noexcept;
  void write(const void *data, size_t length) noexcept;
  Json result() const;
};
} // namespace mtc

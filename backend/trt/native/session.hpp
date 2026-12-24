// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../mtc_trt.h"
#include "debug_values.hpp"
#include "layout.hpp"
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace mtc {
using Json = nlohmann::json;
using Dims = nvinfer1::Dims;
using Bytes = std::vector<unsigned char>;

inline void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
inline void cuda_check(cudaError_t status, const char *action) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(action) + ": " +
                             cudaGetErrorString(status));
}

class Device {
  int previous_{};

public:
  explicit Device(int device) {
    cuda_check(cudaGetDevice(&previous_), "get CUDA device");
    if (previous_ != device)
      cuda_check(cudaSetDevice(device), "select CUDA device");
  }
  Device(const Device &) = delete;
  ~Device() { cudaSetDevice(previous_); }
};

class Logger final : public nvinfer1::ILogger {
public:
  void log(Severity severity, const char *message) noexcept override;
  static thread_local std::string error;
};
extern Logger logger;
Bytes read_file(const std::string &path);
Json dimensions(const Dims &shape);
std::string layer_name(nvinfer1::LayerType type);
std::vector<std::string> modify_outputs(nvinfer1::INetworkDefinition &network,
                                        const Json &settings);
Json network_info(nvinfer1::INetworkDefinition &network, bool attributes);
const char *type_name(nvinfer1::DataType type);
const char *format_name(nvinfer1::TensorFormat format);
Json configure_io(nvinfer1::INetworkDefinition &network, const Json &rules);
ChannelLayout tensor_layout(const nvinfer1::ICudaEngine &engine,
                            const char *name, int profile, size_t width);

class Buffer final : public nvinfer1::IOutputAllocator {
  void *device_{};
  void *host_{};
  size_t device_size_{};
  size_t host_size_{};
  bool is_host_;
  bool direct_;
  // Small packed tensors share the usual batched transfer. Extra stream
  // synchronizations cost more than the host copy below this threshold.
  bool direct_size(size_t bytes) const {
    return direct_ && bytes >= 256 * 1024;
  }
  void reserve_host(size_t size);
  void reserve_data(size_t size);

public:
  std::string name;
  size_t width;
  size_t length{};
  Dims shape{};
  std::vector<int32_t> extents;
  bool bound{};
  bool dynamic{};
  bool deferred{};
  ChannelLayout layout;
  Buffer(std::string tensor, size_t item_size, bool host, bool direct,
         ChannelLayout order)
      : is_host_(host), direct_(direct && !host && !order.enabled()),
        name(std::move(tensor)), width(item_size), layout(order) {}
  Buffer(const Buffer &) = delete;
  ~Buffer() override;
  void resize(const Dims &dims, bool allocate);
  void check_strides(const nvinfer1::IExecutionContext &context) const;
  void *address() const { return is_host_ ? host_ : device_; }
  void *host() const { return host_; }
  bool direct() const { return direct_size(length); }
  void transfer(bool input, cudaStream_t stream);
  void *reallocateOutputAsync(const char *, void *, uint64_t size,
                              uint64_t alignment,
                              cudaStream_t) noexcept override;
  void notifyShape(const char *, const Dims &dims) noexcept override {
    shape = dims;
  }
};

// All formatted buffers in one session share these two staging blocks.
class ChannelTransfer {
  static constexpr size_t block_size = 256 * 1024;
  unsigned char *slots_{};
  cudaEvent_t events_[2]{};
  void reserve();

public:
  ChannelTransfer() = default;
  ChannelTransfer(const ChannelTransfer &) = delete;
  ChannelTransfer &operator=(const ChannelTransfer &) = delete;
  ~ChannelTransfer();
  size_t staging_bytes() const { return slots_ ? 2 * block_size : 0; }
  void upload(Buffer &input, const void *data, bool narrow,
              cudaStream_t stream);
  void download(const Buffer &output, void *dest, bool widen,
                cudaStream_t stream);
};

Json configure_diagnostics(nvinfer1::INetworkDefinition &network,
                           const Json &options);
size_t component_width(nvinfer1::DataType type);

class DebugCapture final : public nvinfer1::IDebugListener {
  mutable std::mutex mutex_;
  DebugValues values_;
  size_t limit_{};
  char error_[1024]{};
  std::string metadata_;
  std::unordered_set<std::string> outputs_;

public:
  void enable(nvinfer1::IExecutionContext &context,
              const std::vector<std::unique_ptr<Buffer>> &outputs,
              size_t limit);
  void reset();
  void check() const;
  size_t bytes() const { return values_.bytes(); }
  const DebugValue &at(size_t index) const { return values_.at(index); }
  MtcTrtView metadata();
  bool processDebugTensor(const void *addr, nvinfer1::TensorLocation location,
                          nvinfer1::DataType type, const Dims &shape,
                          const char *name,
                          cudaStream_t stream) noexcept override;
};

Json configure_weights(nvinfer1::ICudaEngine &engine, const Json &options);

class ActivationMemory {
  std::string strategy_{"static"};
  size_t static_bytes_{}, profile_bytes_{}, required_{}, reserved_{};
  size_t allocations_{};
  void *buffer_{};
  bool fallback_{};

public:
  ActivationMemory() = default;
  ActivationMemory(const ActivationMemory &) = delete;
  ActivationMemory &operator=(const ActivationMemory &) = delete;
  ~ActivationMemory();
  void configure(const nvinfer1::ICudaEngine &engine, int profile,
                 const Json &cfg);
  nvinfer1::ExecutionContextAllocationStrategy policy() const;
  void prepare(nvinfer1::IExecutionContext &context);
  Json stats(bool active) const;
};

struct Session {
  explicit Session(int index) : device(index) {}
  Session(const Session &) = delete;
  ~Session();
  void init(const Json &config, MtcTrtView source, MtcTrtViews samples);
  void build(const Json &config, MtcTrtView source, MtcTrtViews samples);
  void load(const Json &config, MtcTrtView source);
  void bind(int32_t i, const int32_t *dims, size_t rank, MtcTrtView data,
            bool narrow);
  void run();
  void download(int32_t i, void *dest, size_t bytes, bool widen);
  MtcTrtView get(int item, int index);

  int device;
  std::string info;
  std::string layers;
  std::unique_ptr<nvinfer1::IHostMemory> plan;
  std::unique_ptr<nvinfer1::IHostMemory> timing;
  Bytes calibration_cache;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  ActivationMemory activations;
  ChannelTransfer channels;
  DebugCapture capture;
  std::string activation_stats;
  std::vector<std::unique_ptr<Buffer>> inputs, outputs;
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  cudaStream_t stream{};
  cudaEvent_t events[2]{};
  bool complete{};
};
} // namespace mtc

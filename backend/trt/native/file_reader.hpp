// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION &
// AFFILIATES. All rights reserved. SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/trt/file_reader.py and EngineFromPath.
// The C++ IStreamReaderV2 interface can also receive device destinations.
#pragma once

#include "plan_file.hpp"
#include <NvInferRuntime.h>
#include <array>
#include <cuda_runtime_api.h>

namespace mtc {

class EngineReader final : public nvinfer1::IStreamReaderV2 {
  static constexpr size_t kChunk = 512 * 1024;
  struct Window {
    void *data{};
    cudaEvent_t event{};
    bool borrowed{};
  };

  PlanFile file_;
  std::array<Window, 2> windows_{};
  size_t next_{};
  const char *error_{};
  uint64_t to_host_{};
  uint64_t to_device_{};
  uint64_t seeks_{};

  bool fail(const char *message) noexcept;
  bool check(cudaError_t status) noexcept;
  bool wait(Window &window) noexcept;
  bool acquire(Window &window) noexcept;
  int64_t read_device(void *destination, int64_t bytes,
                      cudaStream_t stream) noexcept;

public:
  explicit EngineReader(const std::string &path) : file_(path) {}
  EngineReader(const EngineReader &) = delete;
  EngineReader &operator=(const EngineReader &) = delete;
  ~EngineReader() override;
  int64_t read(void *destination, int64_t bytes,
               cudaStream_t stream) noexcept override;
  bool seek(int64_t offset, nvinfer1::SeekPosition where) noexcept override;
  void finish();

  uint64_t file_bytes() const noexcept {
    return static_cast<uint64_t>(file_.size());
  }
  uint64_t host_bytes() const noexcept { return to_host_; }
  uint64_t device_bytes() const noexcept { return to_device_; }
  uint64_t seeks() const noexcept { return seeks_; }
  size_t staging_bytes() const noexcept;
};

} // namespace mtc

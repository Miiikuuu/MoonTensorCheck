// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace mtc {

// A callback address expires on return. Keep only the latest value of
// each name in this iteration. No SDK or CUDA objects live in this store.
struct DebugValue {
  std::string name;
  std::string dtype;
  std::vector<int32_t> shape;
  std::vector<unsigned char> data;
};

class DebugValues {
  std::vector<DebugValue> values_;
  std::unordered_map<std::string, size_t> indices_;
  size_t bytes_{}, names_{}, limit_{};

public:
  void reset(size_t limit) {
    values_.clear();
    indices_.clear();
    bytes_ = names_ = 0;
    limit_ = limit;
  }

  size_t bytes() const { return bytes_; }
  size_t count() const { return values_.size(); }
  const DebugValue &at(size_t index) const { return values_.at(index); }

  DebugValue &prepare(const std::string &name, const std::string &dtype,
                      std::vector<int32_t> shape, size_t width) {
    if (!limit_ || name.empty() || name.size() > 4096 || dtype.empty() ||
        !width || shape.size() > 8 ||
        std::any_of(shape.begin(), shape.end(), [](int d) { return d < 0; }))
      throw std::runtime_error("invalid debug tensor descriptor");
    auto it = indices_.find(name);
    const auto index = it == indices_.end() ? values_.size() : it->second;
    const bool fresh = index == values_.size();
    const auto previous = fresh ? 0 : values_[index].data.size();
    const auto remaining = limit_ - (bytes_ - previous);
    size_t size = width;
    if (std::find(shape.begin(), shape.end(), 0) != shape.end())
      size = 0;
    else {
      for (const auto dim : shape) {
        if (size > remaining / static_cast<size_t>(dim))
          throw std::runtime_error("debug tensor byte limit exceeded: " + name);
        size *= static_cast<size_t>(dim);
      }
    }
    if (size > remaining)
      throw std::runtime_error("debug tensor byte limit exceeded: " + name);
    if (fresh) {
      if (index >= 4096 || names_ + name.size() > 1024 * 1024)
        throw std::runtime_error("too many TensorRT debug tensors");
      values_.push_back({name, {}, {}, {}});
      indices_.emplace(name, index);
      names_ += name.size();
    }
    auto &value = values_[index];
    value.dtype = dtype;
    value.shape = std::move(shape);
    if (size != previous) {
      // Release the old allocation before a replacement grows or shrinks.
      std::vector<unsigned char>().swap(value.data);
      value.data.resize(size);
    }
    bytes_ = bytes_ - previous + size;
    return value;
  }
};
} // namespace mtc

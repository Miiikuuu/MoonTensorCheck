// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/trt/calibrator.py. Use borrowed packed
// inputs, one reusable allocation per binding and an in-memory cache.
#include "calibration.hpp"
#include <cctype>
#include <cstdio>
#include <set>
#include <sstream>

namespace mtc {
using namespace nvinfer1;

template <class Base> class Callback : public Base {
  Calibration &owner_;

public:
  explicit Callback(Calibration &owner) : owner_(owner) {}
  int32_t getBatchSize() const noexcept override { return 1; }
  bool getBatch(void *bindings[], const char *names[],
                int32_t count) noexcept override {
    return owner_.batch(bindings, names, count);
  }
  const void *readCalibrationCache(size_t &length) noexcept override {
    return owner_.read(length);
  }
  void writeCalibrationCache(const void *data,
                             size_t length) noexcept override {
    owner_.write(data, length);
  }
};

class Legacy final : public Callback<IInt8LegacyCalibrator> {
  const double quantile_;
  const double cutoff_;

public:
  Legacy(Calibration &owner, const Json &spec)
      : Callback(owner), quantile_(spec.at("quantile")),
        cutoff_(spec.at("regression_cutoff")) {}
  double getQuantile() const noexcept override { return quantile_; }
  double getRegressionCutoff() const noexcept override { return cutoff_; }
  const void *readHistogramCache(size_t &length) noexcept override {
    length = 0;
    return nullptr;
  }
  void writeHistogramCache(const void *, size_t) noexcept override {}
};

static uint64_t bits(double value) {
  uint64_t result{};
  std::memcpy(&result, &value, sizeof result);
  return result;
}

void Calibration::validate_cache(const Json &spec,
                                 const INetworkDefinition &net) {
  const auto data = samples_.data[0];
  require(data.data && data.size, "empty calibration cache");
  std::istringstream text(
      std::string(static_cast<const char *>(data.data), data.size));
  std::string header;
  std::getline(text, header);
  const std::string algorithm = spec.at("algorithm");
  if (algorithm == "IInt8LegacyCalibrator") {
    std::istringstream fields(header);
    uint64_t version{}, cutoff{}, quantile{};
    require((fields >> std::hex >> version >> cutoff >> quantile) &&
                version == 0 && cutoff == bits(spec.at("regression_cutoff")) &&
                quantile == bits(spec.at("quantile")) && fields.eof(),
            "legacy calibration cache parameters differ");
  } else {
    std::string expected = "TRT-" + std::to_string(getInferLibVersion()) + "-";
    expected += algorithm == "IInt8MinMaxCalibrator"    ? "MinMaxCalibration"
                : algorithm == "IInt8EntropyCalibrator" ? "EntropyCalibration"
                                                        : "EntropyCalibration2";
    require(header == expected,
            "expected calibration cache header " + expected);
  }
  std::string item;
  std::set<std::string> names;
  while (std::getline(text, item)) {
    const auto offset = item.rfind(": ");
    require(offset != std::string::npos && offset > 0 &&
                item.size() - offset == 10 &&
                std::all_of(item.begin() + offset + 2, item.end(),
                            [](unsigned char c) { return std::isxdigit(c); }) &&
                names.insert(item.substr(0, offset)).second,
            "invalid calibration cache entry");
  }
  require(!names.empty(), "calibration cache has no scales");
  // Some index inputs have no activation scale. At least one of the network's
  // floating-point inputs must be present when any exist.
  bool activation = false, matched = false;
  for (int i = 0; i < net.getNbInputs(); ++i) {
    auto *tensor = net.getInput(i);
    if (tensor->getType() == DataType::kFLOAT ||
        tensor->getType() == DataType::kHALF) {
      activation = true;
      matched |= names.count(tensor->getName()) > 0;
    }
  }
  require(!activation || matched,
          "calibration cache does not match network inputs");
}

Calibration::Calibration(const Json &spec, MtcTrtViews samples, Bytes &cache,
                         INetworkDefinition &network,
                         const IOptimizationProfile *profile)
    : samples_(samples), batches_(spec.at("batches")), cache_(cache) {
  const std::string algorithm = spec.at("algorithm");
  if (algorithm == "IInt8EntropyCalibrator2")
    callback_ = std::make_unique<Callback<IInt8EntropyCalibrator2>>(*this);
  else if (algorithm == "IInt8MinMaxCalibrator")
    callback_ = std::make_unique<Callback<IInt8MinMaxCalibrator>>(*this);
  else if (algorithm == "IInt8EntropyCalibrator")
    callback_ = std::make_unique<Callback<IInt8EntropyCalibrator>>(*this);
  else if (algorithm == "IInt8LegacyCalibrator")
    callback_ = std::make_unique<Legacy>(*this, spec);
  else
    throw std::runtime_error("unknown calibration algorithm");
  require(samples.data && samples.size, "missing calibration samples");
  if (!batches_) {
    require(samples.size == 1, "expected one calibration cache");
    validate_cache(spec, network);
    return;
  }
  const auto &inputs = spec.at("inputs");
  require(!inputs.empty() &&
              inputs.size() == static_cast<size_t>(network.getNbInputs()) &&
              samples.size / batches_ == inputs.size() &&
              samples.size % batches_ == 0,
          "calibration input count mismatch");
  std::map<std::string, ITensor *> by_name;
  for (int i = 0; i < network.getNbInputs(); ++i) {
    auto *tensor = network.getInput(i);
    by_name.emplace(tensor->getName(), tensor);
  }
  for (size_t slot = 0; slot < inputs.size(); ++slot) {
    const auto &info = inputs.at(slot);
    const std::string name = info.at("name");
    require(by_name.count(name) && !inputs_.count(name),
            "invalid calibration input " + name);
    auto *input = by_name.at(name);
    const auto type = input->getType();
    const char *dtype = type == DataType::kINT32   ? "int32"
                        : type == DataType::kINT64 ? "int64"
                        : type == DataType::kBOOL  ? "bool"
                                                   : "float32";
    require(info.at("dtype") == dtype, name + ": calibration dtype mismatch");
    const auto opt = OptProfileSelector::kOPT;
    auto dims = input->getDimensions();
    if (profile && !input->isShapeTensor())
      dims = profile->getDimensions(name.c_str(), opt);
    require(dims.nbDims >= 0 && dimensions(dims) == info.at("shape"),
            name + ": calibration shape must match the last profile's optimum");
    size_t bytes = type == DataType::kINT64  ? 8
                   : type == DataType::kBOOL ? 1
                                             : 4;
    for (int j = 0; j < dims.nbDims; ++j) {
      require(dims.d[j] > 0 &&
                  static_cast<uint64_t>(dims.d[j]) <= SIZE_MAX / bytes,
              name + ": invalid calibration shape");
      bytes *= static_cast<size_t>(dims.d[j]);
    }
    const auto *expected = input->isShapeTensor() && profile
                               ? profile->getShapeValuesV2(name.c_str(), opt)
                               : nullptr;
    const size_t item_size = type == DataType::kINT64 ? 8 : 4;
    if (input->isShapeTensor())
      require(expected &&
                  (type == DataType::kINT32 || type == DataType::kINT64) &&
                  profile->getNbShapeValues(name.c_str()) ==
                      static_cast<int64_t>(bytes / item_size),
              name + ": missing optimum shape tensor values");
    for (size_t b = 0; b < batches_; ++b) {
      const auto &buffer = samples.data[b * inputs.size() + slot];
      require(buffer.data && buffer.size == bytes,
              name + ": calibration size mismatch");
      if (expected) {
        for (size_t i = 0; i < bytes / item_size; ++i) {
          const auto *src =
              static_cast<const unsigned char *>(buffer.data) + i * item_size;
          int64_t value{};
          if (item_size == 8)
            std::memcpy(&value, src, 8);
          else {
            int32_t v{};
            std::memcpy(&v, src, 4);
            value = v;
          }
          require(
              value == expected[i],
              name +
                  ": calibration values must match the optimum shape tensor");
        }
      }
    }
    auto &binding = inputs_[name];
    binding.slot = slot;
    binding.bytes = bytes;
  }
}

void Calibration::fail(const char *message) noexcept {
  if (!*error_)
    std::snprintf(error_, sizeof(error_), "%s", message);
}

bool Calibration::next(void **bindings, const char **names, int count) {
  if (!batches_)
    throw std::runtime_error("TensorRT rejected the calibration cache");
  if (cursor_ == batches_)
    return false;
  require(bindings && names && count > 0 &&
              static_cast<size_t>(count) <= inputs_.size(),
          "invalid calibration bindings");
  for (int i = 0; i < count; ++i) {
    require(names[i] && inputs_.count(names[i]), "missing calibration binding");
    auto &entry = inputs_.at(names[i]);
    if (!entry.device)
      cuda_check(cudaMalloc(&entry.device, entry.bytes),
                 "allocate calibration input");
    const auto &view = samples_.data[cursor_ * inputs_.size() + entry.slot];
    cuda_check(cudaMemcpy(entry.device, view.data, entry.bytes,
                          cudaMemcpyHostToDevice),
               "upload calibration input");
    bindings[i] = entry.device;
  }
  ++cursor_;
  return true;
}

bool Calibration::batch(void **bindings, const char **names,
                        int count) noexcept {
  try {
    return next(bindings, names, count);
  } catch (const std::exception &e) {
    fail(e.what());
  } catch (...) {
    fail("failed to prepare calibration batch");
  }
  return false;
}

const void *Calibration::read(size_t &length) noexcept {
  length = 0;
  if (batches_)
    return nullptr;
  reused_ = true;
  length = samples_.data[0].size;
  return samples_.data[0].data;
}

void Calibration::write(const void *data, size_t length) noexcept {
  if (!data || !length) {
    fail("empty calibration result");
    return;
  }
  try {
    const auto *begin = static_cast<const unsigned char *>(data);
    cache_.assign(begin, begin + length);
  } catch (...) {
    fail("could not retain calibration cache");
  }
}

Json Calibration::result() const {
  require(!*error_, error_);
  require(batches_ ? (cursor_ == batches_ && !cache_.empty()) : reused_,
          "TensorRT did not finish calibration");
  return Json{{"batches", cursor_},
              {"reused", reused_},
              {"cache_bytes", reused_ ? samples_.data[0].size : cache_.size()}};
}
} // namespace mtc

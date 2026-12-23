// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SPDX-License-Identifier: Apache-2.0
//
// Polygraphy 0.53.6 tactic replay format. TensorRT 10.x still exposes
// IAlgorithmSelector. Only install the legacy callback on explicit request.
#pragma once
#include "session.hpp"
#include <mutex>

namespace mtc {
class Selector final : public nvinfer1::IAlgorithmSelector {
  using Algorithm = nvinfer1::IAlgorithm;
  using Context = nvinfer1::IAlgorithmContext;
  using IO = nvinfer1::IAlgorithmIOInfo;
  using Type = nvinfer1::DataType;
  const Json requested_;
  Json chosen_ = Json::object();
  std::mutex lock_;
  char error_[1024]{};

  static const char *dtype(Type value) {
    switch (value) {
    case Type::kFLOAT:
      return "DataType.FLOAT";
    case Type::kHALF:
      return "DataType.HALF";
    case Type::kINT8:
      return "DataType.INT8";
    case Type::kINT32:
      return "DataType.INT32";
    case Type::kBOOL:
      return "DataType.BOOL";
    case Type::kUINT8:
      return "DataType.UINT8";
    case Type::kFP8:
      return "DataType.FP8";
    case Type::kBF16:
      return "DataType.BF16";
    case Type::kINT64:
      return "DataType.INT64";
    case Type::kINT4:
      return "DataType.INT4";
    case Type::kFP4:
      return "DataType.FP4";
    default:
      throw std::runtime_error("unsupported tactic data type");
    }
  }
  static Json tensor(const IO *entry) {
    require(entry, "missing tactic I/O descriptor");
    return Json{{"dtype", dtype(entry->getDataType())},
                {"strides", dimensions(entry->getStrides())},
                {"vectorized_dim", entry->getVectorizedDim()},
                {"components_per_element", entry->getComponentsPerElement()},
                {"polygraphy_class", "TensorInfo"}};
  }
  static Json algorithm(const Context &context, const Algorithm &choice) {
    const auto &variant = choice.getAlgorithmVariant();
    auto inputs = Json::array();
    auto outputs = Json::array();
    for (int i = 0; i < context.getNbInputs(); ++i)
      inputs.push_back(tensor(choice.getAlgorithmIOInfoByIndex(i)));
    for (int i = 0; i < context.getNbOutputs(); ++i)
      outputs.push_back(
          tensor(choice.getAlgorithmIOInfoByIndex(i + context.getNbInputs())));
    return Json{{"implementation", variant.getImplementation()},
                {"tactic", variant.getTactic()},
                {"inputs", inputs},
                {"outputs", outputs},
                {"polygraphy_class", "Algorithm"}};
  }

  void fail(const char *message) noexcept {
    if (!*error_)
      std::snprintf(error_, sizeof(error_), "%s", message);
  }

public:
  explicit Selector(const Json &request)
      : requested_(request.is_null() ? Json::object() : request.at("replay")) {}

  int32_t selectAlgorithms(const Context &context,
                           const Algorithm *const *choices, int32_t count,
                           int32_t *selection) noexcept override {
    std::lock_guard<std::mutex> guard(lock_);
    try {
      const std::string name = context.getName();
      if (!requested_.contains(name)) {
        for (int32_t i = 0; i < count; ++i)
          selection[i] = i;
        return count;
      }
      for (int32_t i = 0; i < count; ++i) {
        if (algorithm(context, *choices[i]) == requested_.at(name)) {
          selection[0] = i;
          return 1;
        }
      }
      throw std::runtime_error("requested tactic unavailable for " + name);
    } catch (const std::exception &e) {
      fail(e.what());
    } catch (...) {
      fail("error selecting a TensorRT tactic");
    }
    return 0;
  }

  void reportAlgorithms(const Context *const *contexts,
                        const Algorithm *const *choices,
                        int32_t count) noexcept override {
    std::lock_guard<std::mutex> guard(lock_);
    try {
      for (int32_t i = 0; i < count; ++i) {
        const std::string name = contexts[i]->getName();
        auto actual = algorithm(*contexts[i], *choices[i]);
        require(!requested_.contains(name) || actual == requested_.at(name),
                "builder selected a different tactic for " + name);
        chosen_[name] = std::move(actual);
      }
    } catch (const std::exception &e) {
      fail(e.what());
    } catch (...) {
      fail("error recording a TensorRT tactic");
    }
  }

  Json finish() {
    std::lock_guard<std::mutex> guard(lock_);
    require(!*error_, error_);
    for (auto it = requested_.begin(); it != requested_.end(); ++it)
      require(chosen_.contains(it.key()),
              "no selected tactic for replay layer " + it.key());
    return Json{{"replay", chosen_}, {"polygraphy_class", "TacticReplayData"}};
  }
};
} // namespace mtc

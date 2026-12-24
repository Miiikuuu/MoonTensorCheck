// SPDX-License-Identifier: Apache-2.0
//
// Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Adapted from Polygraphy SetTensorDatatypes and SetTensorFormats. Restrict
// edits to actual network ports and read back constraints before building.
#include "session.hpp"
#include <unordered_set>

namespace mtc {
using namespace nvinfer1;

namespace {
struct Layout {
  TensorFormat id;
  const char *name;
};

constexpr Layout layouts[] = {
    {TensorFormat::kLINEAR, "linear"},
    {TensorFormat::kCHW2, "chw2"},
    {TensorFormat::kHWC8, "hwc8"},
    {TensorFormat::kCHW4, "chw4"},
    {TensorFormat::kCHW16, "chw16"},
    {TensorFormat::kCHW32, "chw32"},
    {TensorFormat::kDHWC8, "dhwc8"},
    {TensorFormat::kCDHW32, "cdhw32"},
    {TensorFormat::kHWC, "hwc"},
    {TensorFormat::kDLA_LINEAR, "dla_linear"},
    {TensorFormat::kDLA_HWC4, "dla_hwc4"},
    {TensorFormat::kHWC16, "hwc16"},
    {TensorFormat::kDHWC, "dhwc"},
};

constexpr TensorFormats bit(TensorFormat value) {
  return TensorFormats{1} << static_cast<unsigned>(value);
}

DataType find_type(const std::string &name) {
  for (int i = 0; i < EnumMax<DataType>(); ++i) {
    const auto type = static_cast<DataType>(i);
    if (name == type_name(type) && name != "unsupported")
      return type;
  }
  throw std::runtime_error("invalid TensorRT I/O datatype: " + name);
}

TensorFormats mask(const Json &names) {
  require(names.is_array() && !names.empty(), "empty tensor formats");
  TensorFormats bits{};
  for (const auto &name : names) {
    auto choice =
        std::find_if(std::begin(layouts), std::end(layouts),
                     [&](const auto &entry) { return name == entry.name; });
    require(choice != std::end(layouts),
            "invalid TensorRT I/O format: " + name.dump());
    bits |= bit(choice->id);
  }
  return bits;
}
} // namespace

const char *format_name(TensorFormat format) {
  for (const auto &entry : layouts)
    if (entry.id == format)
      return entry.name;
  return "unknown";
}

Json configure_io(INetworkDefinition &network, const Json &rules) {
  // Visit inputs first. An input edit can change the inferred output type.
  std::vector<ITensor *> ports;
  std::unordered_set<std::string> names;
  auto append = [&](ITensor *tensor) {
    require(tensor && tensor->getName(), "missing TensorRT I/O tensor");
    require(names.insert(tensor->getName()).second,
            "duplicate TensorRT I/O name: " + std::string(tensor->getName()));
    ports.push_back(tensor);
  };
  for (int i = 0; i < network.getNbInputs(); ++i)
    append(network.getInput(i));
  for (int i = 0; i < network.getNbOutputs(); ++i)
    append(network.getOutput(i));

  const auto &types = rules.at("datatypes");
  const auto &formats = rules.at("formats");
  const bool all_types =
      rules.contains("all_datatypes") && !rules.at("all_datatypes").is_null();
  const auto &all_formats = rules.at("all_formats");
  require(!all_types || types.empty(), "conflicting TensorRT I/O datatypes");
  require(all_formats.empty() || formats.empty(),
          "conflicting TensorRT I/O formats");
  for (const Json *choices : {&types, &formats}) {
    require(choices->is_object(), "expected TensorRT I/O constraints by name");
    for (auto it = choices->begin(); it != choices->end(); ++it)
      require(names.count(it.key()),
              "unknown TensorRT I/O tensor: " + it.key());
  }

  auto requested_types = Json::object();
  auto allowed = Json::object();
  for (auto *port : ports) {
    const std::string name = port->getName();
    if (all_types || types.contains(name)) {
      const auto type =
          find_type((all_types ? rules.at("all_datatypes") : types.at(name))
                        .get<std::string>());
      port->setType(type);
      require(port->getType() == type,
              "TensorRT rejected I/O datatype for " + name);
      requested_types[name] = type_name(port->getType());
    }
    if (!all_formats.empty() || formats.contains(name)) {
      const auto bits =
          mask(!all_formats.empty() ? all_formats : formats.at(name));
      require(!port->isShapeTensor() || bits == bit(TensorFormat::kLINEAR),
              "shape tensor requires linear format: " + name);
      port->setAllowedFormats(bits);
      const auto actual = port->getAllowedFormats();
      require(actual == bits, "TensorRT rejected I/O formats for " + name);
      auto labels = Json::array();
      for (const auto &entry : layouts)
        if (actual & bit(entry.id))
          labels.push_back(entry.name);
      allowed[name] = std::move(labels);
    }
  }
  return {{"datatypes", std::move(requested_types)},
          {"formats", std::move(allowed)}};
}
} // namespace mtc

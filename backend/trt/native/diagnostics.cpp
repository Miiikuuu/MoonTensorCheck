// SPDX-License-Identifier: Apache-2.0
//
// Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Adapted from Polygraphy MarkDebug and SetDecomposableAttentions.
// Named debug tensors are independent of network outputs.
#include "session.hpp"
#include <unordered_map>

namespace mtc {
using namespace nvinfer1;

Json configure_diagnostics(INetworkDefinition &network, const Json &options) {
  const auto &names = options.at("mark_debug");
  const auto unfused = options.at("unfused").get<bool>();
  const auto decompose = options.at("decomposable_attentions").get<bool>();
  std::unordered_map<std::string, ITensor *> requested;
  for (const auto &value : names) {
    auto name = value.get<std::string>();
    require(!name.empty() && requested.emplace(name, nullptr).second,
            "expected unique TensorRT debug tensor names");
  }
  auto consider = [&](ITensor *port) {
    if (!port || !port->getName())
      return;
    auto it = requested.find(port->getName());
    if (it != requested.end()) {
      require(!it->second || it->second == port,
              "ambiguous TensorRT debug tensor: " + it->first);
      it->second = port;
    }
  };
  auto boundaries = Json::array();
  for (int i = 0; i < network.getNbLayers(); ++i) {
    auto *layer = network.getLayer(i);
    require(layer, "invalid TensorRT network layer");
    if (!requested.empty()) {
      for (int j = 0; j < layer->getNbInputs(); ++j)
        consider(layer->getInput(j));
      for (int j = 0; j < layer->getNbOutputs(); ++j)
        consider(layer->getOutput(j));
    }
    if (!decompose)
      continue;
#if NV_TENSORRT_VERSION >= 101600
    if (layer->getType() == LayerType::kATTENTION_INPUT) {
      auto *attention =
          static_cast<IAttentionInputLayer *>(layer)->getAttention();
      require(attention && attention->setDecomposable(true) &&
                  attention->getDecomposable(),
              "TensorRT rejected attention decomposition");
      boundaries.push_back(layer->getName() ? layer->getName() : "");
    }
#else
    throw std::runtime_error("attention decomposition requires TensorRT 10.16");
#endif
  }
  for (const auto &value : names) {
    const auto &name = value.get_ref<const std::string &>();
    auto *tensor = requested.at(name);
    require(tensor, "unknown TensorRT debug tensor: " + name);
    require(network.markDebug(*tensor) && network.isDebugTensor(*tensor),
            "TensorRT rejected debug tensor: " + name);
  }
  if (unfused) {
#if NV_TENSORRT_VERSION >= 101600
    require(network.markUnfusedTensorsAsDebugTensors(),
            "TensorRT rejected unfused debug tensors");
#else
    throw std::runtime_error(
        "rebuild with TensorRT 10.16 to mark unfused tensors");
#endif
  }
  return {{"mark_debug", names},
          {"unfused", unfused},
          {"decomposable_attentions", decompose},
          {"attention_inputs", std::move(boundaries)}};
}
} // namespace mtc

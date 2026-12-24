// SPDX-License-Identifier: Apache-2.0
//
// Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Adapted from Polygraphy backend/trt/loader.py ModifyNetworkOutputs.
// Operate on the parser's network before the SDK builds an engine.
#include "outputs.hpp"
#include "session.hpp"
#include <unordered_map>

namespace mtc {
using namespace nvinfer1;

namespace {
// Track nested control flow along data dependencies. Unrelated layers
// interleaved with a loop remain eligible for layerwise inspection.
int depth_of(ILayer &layer, const std::unordered_map<ITensor *, int> &depths) {
  const auto type = layer.getType();
  int depth = 0;
  for (int index = 0; index < layer.getNbInputs(); ++index) {
    const auto input = depths.find(layer.getInput(index));
    if (input != depths.end())
      depth = std::max(depth, input->second);
  }
  if (type == LayerType::kITERATOR || type == LayerType::kRECURRENCE ||
      type == LayerType::kCONDITIONAL_INPUT)
    return depth + 1;
  if (type == LayerType::kLOOP_OUTPUT || type == LayerType::kCONDITIONAL_OUTPUT)
    return std::max(0, depth - 1);
  return depth;
}
} // namespace

std::vector<std::string> modify_outputs(INetworkDefinition &network,
                                        const Json &settings) {
  using Names = std::vector<std::string>;
  const OutputRules rules{settings.at("all").get<bool>(),
                          settings.at("names").get<Names>(),
                          settings.at("layer_types").get<Names>(),
                          settings.at("exclude").get<Names>()};
  std::unordered_map<std::string, ITensor *> tensors;
  std::unordered_map<ITensor *, int> depths;
  std::vector<OutputPort> ports;
  for (int i = 0; i < network.getNbLayers(); ++i) {
    auto *layer = network.getLayer(i);
    const auto depth = depth_of(*layer, depths);
    const auto type = layer_name(layer->getType());
    for (int j = 0; j < layer->getNbOutputs(); ++j) {
      auto *tensor = layer->getOutput(j);
      if (!tensor || tensor->isNetworkInput())
        continue;
      depths[tensor] = depth;
      ports.push_back({tensor->getName(), type, depth != 0});
      tensors.emplace(tensor->getName(), tensor);
    }
  }

  Names original;
  for (int i = 0; i < network.getNbOutputs(); ++i)
    original.emplace_back(network.getOutput(i)->getName());
  auto selected = select_outputs(ports, original, rules);
  if (selected == original)
    return selected;

  // Indices change as outputs are removed. Keep the original order for
  // exclusions and use user order for explicit names and layer types.
  for (int i = network.getNbOutputs() - 1; i >= 0; --i) {
    auto *tensor = network.getOutput(i);
    network.unmarkOutput(*tensor);
    require(!tensor->isNetworkOutput(),
            "cannot unmark TensorRT output: " + std::string(tensor->getName()));
  }
  for (const auto &name : selected) {
    auto *tensor = tensors.at(name);
    network.markOutput(*tensor);
    require(tensor->isNetworkOutput(), "cannot mark TensorRT output: " + name);
  }
  require(static_cast<size_t>(network.getNbOutputs()) == selected.size(),
          "TensorRT output count changed unexpectedly");
  for (int i = 0; i < network.getNbOutputs(); ++i)
    require(selected[i] == network.getOutput(i)->getName(),
            "TensorRT output order changed unexpectedly");
  return selected;
}
} // namespace mtc

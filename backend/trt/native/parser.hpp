// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "session.hpp"
#include <type_traits>

namespace mtc {
// The parser can be packaged separately from TensorRT. Check for the
// specific enum member in its headers instead of assuming a version.
template <typename Flag, typename = void> struct PluginOverride {
  static uint32_t bit() {
    throw std::runtime_error(
        "the installed ONNX parser lacks ENABLE_PLUGIN_OVERRIDE");
  }
};

template <typename Flag>
struct PluginOverride<Flag,
                      std::void_t<decltype(Flag::kENABLE_PLUGIN_OVERRIDE)>> {
  static uint32_t bit() {
    return 1U << static_cast<uint32_t>(Flag::kENABLE_PLUGIN_OVERRIDE);
  }
};

template <typename Parser>
void apply_parser_options(Parser &parser, const Json &options) {
  using Flag = nvonnxparser::OnnxParserFlag;
  auto mask = parser.getFlags();
  const auto &flags = options.at("flags");
  if (!flags.empty()) {
    mask = 0;
    for (const auto &name : flags) {
      if (name == "NATIVE_INSTANCENORM")
        mask |= 1U << static_cast<uint32_t>(Flag::kNATIVE_INSTANCENORM);
      else if (name == "ENABLE_PLUGIN_OVERRIDE")
        mask |= PluginOverride<Flag>::bit();
      else
        throw std::runtime_error("unsupported TensorRT ONNX parser flag");
    }
    parser.setFlags(mask);
  }
  if (options.at("plugin_instancenorm").get<bool>()) {
    parser.clearFlag(Flag::kNATIVE_INSTANCENORM);
    mask &= ~(1U << static_cast<uint32_t>(Flag::kNATIVE_INSTANCENORM));
  }
  require(parser.getFlags() == mask, "TensorRT rejected ONNX parser flags");
}
} // namespace mtc

// SPDX-License-Identifier: Apache-2.0
// Build real attention boundary layers. ONNX parsers can lower Attention
// into elementary operations, which cannot exercise setDecomposable().
#include "session.hpp"
#include <cstdio>

namespace {
class TestLogger final : public nvinfer1::ILogger {
  void log(Severity level, const char *message) noexcept override {
    if (level <= Severity::kERROR)
      std::fprintf(stderr, "%s\n", message);
  }
};

void check_attention() {
  using namespace nvinfer1;
  using mtc::require;
  TestLogger logger;
  std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
  require(builder != nullptr, "create attention test builder");
  auto flags = 1U << static_cast<unsigned>(
                   NetworkDefinitionCreationFlag::kSTRONGLY_TYPED);
  std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(flags));
  require(network != nullptr, "create explicit attention network");
  const Dims4 dims{1, 2, 16, 32};
  auto *q = network->addInput("queries", DataType::kHALF, dims);
  auto *k = network->addInput("keys", DataType::kHALF, dims);
  auto *v = network->addInput("values", DataType::kHALF, dims);
  require(q && k && v, "create attention inputs");
  auto *attention = network->addAttention(
      *q, *k, *v, AttentionNormalizationOp::kSOFTMAX, false);
  require(attention && !attention->getDecomposable(), "default attention mode");
  auto report = mtc::configure_diagnostics(
      *network, {{"decomposable_attentions", true},
                 {"unfused", false},
                 {"mark_debug", mtc::Json::array()}});
  require(!report.at("attention_inputs").empty(), "missing attention boundary");
  require(attention->getDecomposable(), "attention fallback not enabled");
}
} // namespace

int main() {
  try {
    check_attention();
    std::puts("TensorRT attention boundaries and fallback verified");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

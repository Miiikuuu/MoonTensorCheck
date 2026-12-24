// SPDX-License-Identifier: Apache-2.0
//
// Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Adapted from Polygraphy backend/trt/loader.py and backend/trt/util.py.
// Record network structure before optimization. Never copy weight payloads
// into inspection JSON or the visualization graph.
#include "session.hpp"

namespace mtc {
using namespace nvinfer1;

namespace {

// Enum values match TensorRT 10.16. Preserve newer unknown IDs without
// indexing past the local name table or depending on Python bindings.
template <typename Enum, size_t N>
std::string enum_label(Enum value, const char *const (&names)[N]) {
  const size_t id = static_cast<size_t>(value);
  if (id < N)
    return names[id];
  return "UNKNOWN_" + std::to_string(static_cast<int32_t>(value));
}

} // namespace

std::string layer_name(LayerType value) {
  static constexpr const char *names[] = {"CONVOLUTION",
                                          "CAST",
                                          "ACTIVATION",
                                          "POOLING",
                                          "LRN",
                                          "SCALE",
                                          "SOFTMAX",
                                          "DECONVOLUTION",
                                          "CONCATENATION",
                                          "ELEMENTWISE",
                                          "PLUGIN",
                                          "UNARY",
                                          "PADDING",
                                          "SHUFFLE",
                                          "REDUCE",
                                          "TOPK",
                                          "GATHER",
                                          "MATRIX_MULTIPLY",
                                          "RAGGED_SOFTMAX",
                                          "CONSTANT",
                                          "IDENTITY",
                                          "PLUGIN_V2",
                                          "SLICE",
                                          "SHAPE",
                                          "PARAMETRIC_RELU",
                                          "RESIZE",
                                          "TRIP_LIMIT",
                                          "RECURRENCE",
                                          "ITERATOR",
                                          "LOOP_OUTPUT",
                                          "SELECT",
                                          "FILL",
                                          "QUANTIZE",
                                          "DEQUANTIZE",
                                          "CONDITION",
                                          "CONDITIONAL_INPUT",
                                          "CONDITIONAL_OUTPUT",
                                          "SCATTER",
                                          "EINSUM",
                                          "ASSERTION",
                                          "ONE_HOT",
                                          "NON_ZERO",
                                          "GRID_SAMPLE",
                                          "NMS",
                                          "REVERSE_SEQUENCE",
                                          "NORMALIZATION",
                                          "PLUGIN_V3",
                                          "SQUEEZE",
                                          "UNSQUEEZE",
                                          "CUMULATIVE",
                                          "DYNAMIC_QUANTIZE",
                                          "ATTENTION_INPUT",
                                          "ATTENTION_OUTPUT",
                                          "ROTARY_EMBEDDING",
                                          "KV_CACHE_UPDATE",
                                          "MOE",
                                          "DIST_COLLECTIVE"};
  return enum_label(value, names);
}

namespace {
std::string label(ActivationType value) {
  static constexpr const char *names[] = {
      "RELU",     "SIGMOID",      "TANH",        "LEAKY_RELU",
      "ELU",      "SELU",         "SOFTSIGN",    "SOFTPLUS",
      "CLIP",     "HARD_SIGMOID", "SCALED_TANH", "THRESHOLDED_RELU",
      "GELU_ERF", "GELU_TANH"};
  return enum_label(value, names);
}

std::string label(PaddingMode value) {
  static constexpr const char *names[] = {
      "EXPLICIT_ROUND_DOWN", "EXPLICIT_ROUND_UP", "SAME_UPPER", "SAME_LOWER"};
  return enum_label(value, names);
}

std::string label(PoolingType value) {
  static constexpr const char *names[] = {"MAX", "AVERAGE",
                                          "MAX_AVERAGE_BLEND"};
  return enum_label(value, names);
}

std::string label(ScaleMode value) {
  static constexpr const char *names[] = {"UNIFORM", "CHANNEL", "ELEMENTWISE"};
  return enum_label(value, names);
}

std::string label(ElementWiseOperation value) {
  static constexpr const char *names[] = {
      "SUM",       "PROD", "MAX", "MIN", "SUB",   "DIV",     "POW",
      "FLOOR_DIV", "AND",  "OR",  "XOR", "EQUAL", "GREATER", "LESS"};
  return enum_label(value, names);
}

std::string label(GatherMode value) {
  static constexpr const char *names[] = {"DEFAULT", "ELEMENT", "ND"};
  return enum_label(value, names);
}

std::string label(UnaryOperation value) {
  static constexpr const char *names[] = {
      "EXP",   "LOG",   "SQRT",  "RECIP", "ABS",   "NEG",  "SIN",
      "COS",   "TAN",   "SINH",  "COSH",  "ASIN",  "ACOS", "ATAN",
      "ASINH", "ACOSH", "ATANH", "CEIL",  "FLOOR", "ERF",  "NOT",
      "SIGN",  "ROUND", "ISINF", "ISNAN"};
  return enum_label(value, names);
}

std::string label(ReduceOperation value) {
  static constexpr const char *names[] = {"SUM", "PROD", "MAX",
                                          "MIN", "AVG",  "NONE"};
  return enum_label(value, names);
}

std::string label(SampleMode value) {
  static constexpr const char *names[] = {"STRICT_BOUNDS", "WRAP", "CLAMP",
                                          "FILL", "REFLECT"};
  return enum_label(value, names);
}

std::string label(TopKOperation value) {
  static constexpr const char *names[] = {"MAX", "MIN"};
  return enum_label(value, names);
}

std::string label(MatrixOperation value) {
  static constexpr const char *names[] = {"NONE", "TRANSPOSE", "VECTOR"};
  return enum_label(value, names);
}

Json shape(const Dims &dims) {
  if (dims.nbDims <= 0)
    return "None";
  return dimensions(dims);
}

template <typename Layer> Json spatial(const Layer &layer) {
  return {{"stride_nd", shape(layer.getStrideNd())},
          {"pre_padding", shape(layer.getPrePadding())},
          {"post_padding", shape(layer.getPostPadding())},
          {"padding_mode", label(layer.getPaddingMode())}};
}

template <typename Layer> Json convolution(const Layer &layer) {
  auto result = spatial(layer);
  result["num_output_maps"] = layer.getNbOutputMaps();
  result["num_groups"] = layer.getNbGroups();
  result["kernel_size_nd"] = shape(layer.getKernelSizeNd());
  result["dilation_nd"] = shape(layer.getDilationNd());
  return result;
}

Json parameters(const ILayer &layer) {
  // Query only documented fields for this subtype. Dynamic shape parameters
  // arrive through input edges and have no static dimensions to read.
  switch (layer.getType()) {
  case LayerType::kCONVOLUTION:
    return convolution(static_cast<const IConvolutionLayer &>(layer));
  case LayerType::kDECONVOLUTION:
    return convolution(static_cast<const IDeconvolutionLayer &>(layer));
  case LayerType::kPOOLING: {
    const auto &op = static_cast<const IPoolingLayer &>(layer);
    auto result = spatial(op);
    result["type"] = label(op.getPoolingType());
    result["window_size_nd"] = shape(op.getWindowSizeNd());
    result["average_count_excludes_padding"] =
        op.getAverageCountExcludesPadding();
    return result;
  }
  case LayerType::kACTIVATION: {
    const auto &op = static_cast<const IActivationLayer &>(layer);
    return {{"type", label(op.getActivationType())},
            {"alpha", op.getAlpha()},
            {"beta", op.getBeta()}};
  }
  case LayerType::kSCALE: {
    const auto &op = static_cast<const IScaleLayer &>(layer);
    return {{"mode", label(op.getMode())},
            {"channel_axis", op.getChannelAxis()}};
  }
  case LayerType::kLRN: {
    const auto &op = static_cast<const ILRNLayer &>(layer);
    return {{"alpha", op.getAlpha()},
            {"beta", op.getBeta()},
            {"k", op.getK()},
            {"window_size", op.getWindowSize()}};
  }
  case LayerType::kSOFTMAX:
    return {{"axes", static_cast<const ISoftMaxLayer &>(layer).getAxes()}};
  case LayerType::kCONCATENATION:
    return {
        {"axis", static_cast<const IConcatenationLayer &>(layer).getAxis()}};
  case LayerType::kELEMENTWISE:
    return {
        {"op",
         label(static_cast<const IElementWiseLayer &>(layer).getOperation())}};
  case LayerType::kUNARY:
    return {
        {"op", label(static_cast<const IUnaryLayer &>(layer).getOperation())}};
  case LayerType::kSHUFFLE: {
    const auto &op = static_cast<const IShuffleLayer &>(layer);
    Json result{{"zero_is_placeholder", op.getZeroIsPlaceholder()}};
    if (layer.getNbInputs() == 1)
      result["reshape_dims"] = shape(op.getReshapeDimensions());
    return result;
  }
  case LayerType::kREDUCE: {
    const auto &op = static_cast<const IReduceLayer &>(layer);
    return {{"op", label(op.getOperation())},
            {"axes", op.getReduceAxes()},
            {"keep_dims", op.getKeepDimensions()}};
  }
  case LayerType::kTOPK: {
    const auto &op = static_cast<const ITopKLayer &>(layer);
    return {{"op", label(op.getOperation())},
            {"axes", op.getReduceAxes()},
            {"k", op.getK()}};
  }
  case LayerType::kGATHER: {
    const auto &op = static_cast<const IGatherLayer &>(layer);
    return {{"axis", op.getGatherAxis()},
            {"mode", label(op.getMode())},
            {"num_elementwise_dims", op.getNbElementWiseDims()}};
  }
  case LayerType::kMATRIX_MULTIPLY: {
    const auto &op = static_cast<const IMatrixMultiplyLayer &>(layer);
    return {{"op0", label(op.getOperation(0))},
            {"op1", label(op.getOperation(1))}};
  }
  case LayerType::kSLICE: {
    const auto &op = static_cast<const ISliceLayer &>(layer);
    Json result{{"mode", label(op.getMode())}};
    if (layer.getNbInputs() == 1) {
      result["start"] = shape(op.getStart());
      result["shape"] = shape(op.getSize());
      result["stride"] = shape(op.getStride());
    }
    return result;
  }
  case LayerType::kRESIZE: {
    const auto &op = static_cast<const IResizeLayer &>(layer);
    static constexpr const char *modes[] = {"NEAREST", "LINEAR", "CUBIC"};
    static constexpr const char *transforms[] = {"ALIGN_CORNERS", "ASYMMETRIC",
                                                 "HALF_PIXEL"};
    static constexpr const char *rounding[] = {"HALF_UP", "HALF_DOWN", "FLOOR",
                                               "CEIL"};
    return {
        {"resize_mode", enum_label(op.getResizeMode(), modes)},
        {"coordinate_transformation",
         enum_label(op.getCoordinateTransformation(), transforms)},
        {"nearest_rounding", enum_label(op.getNearestRounding(), rounding)}};
  }
  case LayerType::kQUANTIZE:
    return {{"axis", static_cast<const IQuantizeLayer &>(layer).getAxis()}};
  case LayerType::kDEQUANTIZE:
    return {{"axis", static_cast<const IDequantizeLayer &>(layer).getAxis()}};
  case LayerType::kNORMALIZATION: {
    const auto &op = static_cast<const INormalizationLayer &>(layer);
    return {{"axes", op.getAxes()},
            {"epsilon", op.getEpsilon()},
            {"num_groups", op.getNbGroups()}};
  }
  default:
    return Json::object();
  }
}

Json port(const ITensor &tensor) {
  return {{"name", tensor.getName()},
          {"shape", dimensions(tensor.getDimensions())},
          {"dtype", type_name(tensor.getType())}};
}

} // namespace

Json network_info(INetworkDefinition &network, bool attributes) {
  auto layers = Json::array();
  for (int i = 0; i < network.getNbLayers(); ++i) {
    auto *layer = network.getLayer(i);
    auto inputs = Json::array();
    auto outputs = Json::array();
    bool eligible =
        layer->getType() != LayerType::kCONSTANT && layer->getNbOutputs() > 0;
    for (int j = 0; j < layer->getNbInputs(); ++j) {
      auto *t = layer->getInput(j);
      if (t)
        inputs.push_back(t->getName());
    }
    for (int j = 0; j < layer->getNbOutputs(); ++j) {
      auto *t = layer->getOutput(j);
      eligible &=
          t && t->isExecutionTensor() &&
          (t->getType() == DataType::kFLOAT ||
           t->getType() == DataType::kHALF || t->getType() == DataType::kBF16 ||
           t->getType() == DataType::kINT8);
      if (t)
        outputs.push_back(port(*t));
    }
    layers.push_back(
        {{"name", layer->getName()},
         {"type", static_cast<int>(layer->getType())},
         {"op", layer_name(layer->getType())},
         {"attributes", attributes ? parameters(*layer) : Json::object()},
         {"index", i},
         {"precision_eligible", eligible},
         {"inputs", std::move(inputs)},
         {"outputs", std::move(outputs)}});
  }
  auto shapes = Json::array();
  auto inputs = Json::array();
  auto outputs = Json::array();
  for (int i = 0; i < network.getNbInputs(); ++i) {
    auto *input = network.getInput(i);
    inputs.push_back(port(*input));
    if (input->isShapeTensor())
      shapes.push_back(input->getName());
  }
  for (int i = 0; i < network.getNbOutputs(); ++i)
    outputs.push_back(port(*network.getOutput(i)));
  Json result{{"name", network.getName()},
              {"shape_inputs", std::move(shapes)},
              {"inputs", std::move(inputs)},
              {"outputs", std::move(outputs)}};
  result["layers"] = std::move(layers);
  return result;
}

} // namespace mtc

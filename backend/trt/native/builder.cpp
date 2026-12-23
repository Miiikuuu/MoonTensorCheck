// SPDX-License-Identifier: Apache-2.0
// TensorRT network parsing and serialization. The MoonBit layer validates
// user options. Network-specific checks stay next to the actual SDK calls.
#include "calibration.hpp"
#include "selector.hpp"
#include "session.hpp"
#include <set>

namespace mtc {
using namespace nvinfer1;

static Json errors(const nvonnxparser::IParser &parser) {
  auto result = Json::array();
  for (int i = 0; i < parser.getNbErrors(); ++i) {
    const auto *e = parser.getError(i);
    if (!e)
      continue;
    result.push_back({{"code", static_cast<int>(e->code())},
                      {"index", e->node()},
                      {"node", e->nodeName() ? e->nodeName() : ""},
                      {"op", e->nodeOperator() ? e->nodeOperator() : ""},
                      {"description", e->desc() ? e->desc() : ""}});
  }
  return result;
}

static Json capability(nvonnxparser::IParser &parser, MtcTrtView model,
                       const std::string &path) {
  Bytes storage;
  if (!model.size) {
    storage = read_file(path);
    model = {storage.data(), storage.size()};
  }
  bool supported = parser.supportsModelV2(
      model.data, model.size, path.empty() ? nullptr : path.c_str());
  Json result{{"supported", supported},
              {"errors", errors(parser)},
              {"subgraphs", Json::array()}};
  const auto count = parser.getNbSubgraphs();
  for (int64_t i = 0; i < count; ++i) {
    int64_t n{};
    auto *ids = parser.getSubgraphNodes(i, n);
    auto nodes = Json::array();
    if (ids) {
      for (int64_t j = 0; j < n; ++j)
        nodes.push_back(ids[j]);
    }
    result["subgraphs"].push_back(
        {{"supported", parser.isSubgraphSupported(i)}, {"nodes", nodes}});
  }
  return result;
}

static Json network_info(INetworkDefinition &network) {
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
        outputs.push_back({{"name", t->getName()},
                           {"shape", dimensions(t->getDimensions())},
                           {"dtype", type_name(t->getType())}});
    }
    layers.push_back({{"name", layer->getName()},
                      {"type", static_cast<int>(layer->getType())},
                      {"index", i},
                      {"precision_eligible", eligible},
                      {"inputs", inputs},
                      {"outputs", outputs}});
  }
  auto shapes = Json::array();
  for (int i = 0; i < network.getNbInputs(); ++i) {
    auto *input = network.getInput(i);
    if (input->isShapeTensor())
      shapes.push_back(input->getName());
  }
  return Json{{"name", network.getName()},
              {"layers", layers},
              {"shape_inputs", shapes}};
}

static IOptimizationProfile *add_profiles(IBuilder &builder,
                                          INetworkDefinition &network,
                                          IBuilderConfig &config,
                                          const Json &profiles) {
  std::set<std::string> names;
  bool needs_profile = false;
  for (int i = 0; i < network.getNbInputs(); ++i) {
    auto *input = network.getInput(i);
    names.insert(input->getName());
    const auto d = input->getDimensions();
    require(d.nbDims >= 0, "unknown input rank");
    needs_profile |= input->isShapeTensor() ||
                     std::find(d.d, d.d + d.nbDims, -1) != d.d + d.nbDims;
  }
  if (!needs_profile && profiles.empty())
    return nullptr;
  IOptimizationProfile *last = nullptr;
  const auto fallback = Json::object();
  for (size_t p = 0; p < std::max<size_t>(profiles.size(), 1); ++p) {
    const auto &ranges = profiles.empty() ? fallback : profiles.at(p);
    for (auto it = ranges.begin(); it != ranges.end(); ++it)
      require(names.count(it.key()), "unknown profile input " + it.key());
    auto *profile =
        builder.createOptimizationProfile(); // The builder retains ownership.
    require(profile, "cannot create optimization profile");
    for (int i = 0; i < network.getNbInputs(); ++i) {
      auto *input = network.getInput(i);
      const std::string name = input->getName();
      for (auto selector : {OptProfileSelector::kMIN, OptProfileSelector::kOPT,
                            OptProfileSelector::kMAX}) {
        const char *key = selector == OptProfileSelector::kMIN   ? "min"
                          : selector == OptProfileSelector::kOPT ? "opt"
                                                                 : "max";
        auto dims = input->getDimensions();
        if (input->isShapeTensor()) {
          require(ranges.contains(name),
                  name + ": provide min/opt/max shape tensor values");
          const auto data = ranges.at(name).at(key).get<std::vector<int64_t>>();
          require(data.size() <= INT32_MAX &&
                      profile->setShapeValuesV2(name.c_str(), selector,
                                                data.data(),
                                                static_cast<int>(data.size())),
                  name + ": invalid shape tensor values");
          continue;
        }
        if (ranges.contains(name)) {
          const auto &given = ranges.at(name).at(key);
          require(static_cast<int>(given.size()) == dims.nbDims,
                  name + ": profile rank mismatch");
          for (int j = 0; j < dims.nbDims; ++j) {
            const auto value = given.at(j).get<int64_t>();
            require(dims.d[j] == -1 || dims.d[j] == value,
                    name + ": cannot override static dimension");
            dims.d[j] = value;
          }
        } else {
          for (int j = 0; j < dims.nbDims; ++j)
            if (dims.d[j] == -1)
              dims.d[j] = 1;
        }
        require(profile->setDimensions(name.c_str(), selector, dims),
                name + ": invalid profile dimensions");
      }
    }
    require(profile->isValid() && config.addOptimizationProfile(profile) >= 0,
            "invalid optimization profile");
    last = profile;
  }
  return last;
}

static void set_precision(INetworkDefinition &network, const Json &settings) {
  std::set<std::string> assigned;
  for (int i = 0; i < network.getNbLayers(); ++i) {
    auto *layer = network.getLayer(i);
    const std::string name = layer->getName();
    if (!settings.contains(name) && !settings.contains("*"))
      continue;
    const std::string key = settings.contains(name) ? name : "*";
    const auto dtype = settings.at(key).get<std::string>();
    if (dtype == "float32")
      layer->setPrecision(DataType::kFLOAT);
    else if (dtype == "float16")
      layer->setPrecision(DataType::kHALF);
    else if (dtype == "bfloat16")
      layer->setPrecision(DataType::kBF16);
    else if (dtype == "int8")
      layer->setPrecision(DataType::kINT8);
    else
      throw std::runtime_error("invalid layer precision " + dtype);
    assigned.insert(key);
  }
  for (auto it = settings.begin(); it != settings.end(); ++it)
    require(assigned.count(it.key()), "unknown precision layer " + it.key());
}

static void configure(IBuilderConfig &config, const Json &options) {
  if (options.at("fp16").get<bool>())
    config.setFlag(BuilderFlag::kFP16);
  if (options.at("bf16").get<bool>())
    config.setFlag(BuilderFlag::kBF16);
  if (options.at("int8").get<bool>())
    config.setFlag(BuilderFlag::kINT8);
  if (!options.at("tf32").get<bool>())
    config.clearFlag(BuilderFlag::kTF32);
  if (options.at("sparse").get<bool>())
    config.setFlag(BuilderFlag::kSPARSE_WEIGHTS);
  if (options.at("refittable").get<bool>())
    config.setFlag(BuilderFlag::kREFIT);
  if (options.at("version_compatible").get<bool>())
    config.setFlag(BuilderFlag::kVERSION_COMPATIBLE);
  if (options.at("precision_constraints") == "obey")
    config.setFlag(BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);
  if (options.at("precision_constraints") == "prefer")
    config.setFlag(BuilderFlag::kPREFER_PRECISION_CONSTRAINTS);
  const uint64_t workspace = options.at("workspace");
  if (workspace)
    config.setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, workspace);
  config.setBuilderOptimizationLevel(
      options.at("optimization_level").get<int>());
  config.setAvgTimingIterations(options.at("timing_iterations").get<int>());
  auto verbosity = options.at("verbosity");
  config.setProfilingVerbosity(
      verbosity == "detailed" ? ProfilingVerbosity::kDETAILED
      : verbosity == "none"   ? ProfilingVerbosity::kNONE
                              : ProfilingVerbosity::kLAYER_NAMES_ONLY);
}

void Session::build(const Json &cfg, MtcTrtView source, MtcTrtViews samples) {
  std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
  require(builder != nullptr, "cannot create builder");
  const auto &options = cfg.at("build");
  const auto flags = options.at("strongly_typed").get<bool>()
                         ? (1U << static_cast<uint32_t>(
                                NetworkDefinitionCreationFlag::kSTRONGLY_TYPED))
                         : 0U;
  std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(flags));
  require(network != nullptr, "cannot create network");
  std::unique_ptr<nvonnxparser::IParser> parser(
      nvonnxparser::createParser(*network, logger));
  require(parser != nullptr, "cannot create ONNX parser");
  const std::string path = cfg.at("path");
  if (cfg.at("action") == "capability") {
    info = capability(*parser, source, path).dump();
    return;
  }
  const bool parsed =
      source.size
          ? parser->parse(source.data, source.size,
                          path.empty() ? nullptr : path.c_str())
          : parser->parseFromFile(path.c_str(),
                                  static_cast<int>(ILogger::Severity::kERROR));
  if (!parsed)
    throw std::runtime_error("ONNX parser rejected graph: " +
                             errors(*parser).dump());
  if (cfg.at("action") == "network") {
    info = network_info(*network).dump();
    return;
  }
  std::unique_ptr<Selector> selector;
  std::unique_ptr<Calibration> calibration;
  std::unique_ptr<ITimingCache> cache;
  std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
  require(config != nullptr, "cannot create builder configuration");
  configure(*config, options);
  set_precision(*network, options.at("precisions"));
  auto *last =
      add_profiles(*builder, *network, *config, options.at("profiles"));
  if (options.contains("calibration") && !options.at("calibration").is_null()) {
    for (int i = 0; i < network->getNbLayers(); ++i) {
      const auto type = network->getLayer(i)->getType();
      require(type != LayerType::kQUANTIZE && type != LayerType::kDEQUANTIZE,
              "explicit Q/DQ networks do not use a calibrator");
    }
    calibration = std::make_unique<Calibration>(
        options.at("calibration"), samples, calibration_cache, *network, last);
    if (last)
      require(config->setCalibrationProfile(last),
              "invalid calibration profile");
    config->setInt8Calibrator(calibration->callback());
  }
  if (options.at("collect_tactics").get<bool>() ||
      !options.at("tactics").is_null()) {
    selector = std::make_unique<Selector>(options.at("tactics"));
    config->setFlag(BuilderFlag::kDISABLE_TIMING_CACHE);
    config->setAlgorithmSelector(selector.get());
  }
  const std::string load_cache = options.at("timing_cache");
  if (!load_cache.empty() || options.at("collect_timing").get<bool>()) {
    const Bytes data = load_cache.empty() ? Bytes{} : read_file(load_cache);
    cache.reset(config->createTimingCache(data.empty() ? nullptr : data.data(),
                                          data.size()));
    require(cache && config->setTimingCache(*cache, false),
            "cannot load timing cache for this device");
  }
  plan.reset(builder->buildSerializedNetwork(*network, *config));
  const Json tactics = selector ? selector->finish() : Json(nullptr);
  const Json calibrated = calibration ? calibration->result() : Json(nullptr);
  if (!plan && selector && options.at("optimization_level") == 0)
    throw std::runtime_error(
        "engine build failed with tactic selection at optimization level 0, "
        "try omitting --builder-optimization-level");
  require(plan != nullptr && plan->size(), "engine build failed");
  if (options.at("collect_timing").get<bool>()) {
    timing.reset(cache->serialize());
    require(timing != nullptr, "cannot serialize timing cache");
  }
  info = Json{{"size", plan->size()},
              {"tactics", tactics},
              {"calibration", calibrated},
              {"num_layers", network->getNbLayers()},
              {"num_profiles", config->getNbOptimizationProfiles()}}
             .dump();
}
} // namespace mtc

// SPDX-License-Identifier: Apache-2.0
// TensorRT network parsing and serialization. The MoonBit layer validates
// user options. Network-specific checks stay next to the actual SDK calls.
#include "calibration.hpp"
#include "controls.hpp"
#include "parser.hpp"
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
  if (options.contains("preview_features") &&
      !options.at("preview_features").is_null()) {
    const auto selected =
        options.at("preview_features").get<std::set<std::string>>();
    auto feature = [&](PreviewFeature flag, const char *name) {
      const bool enabled = selected.count(name) != 0;
      config.setPreviewFeature(flag, enabled);
      require(config.getPreviewFeature(flag) == enabled,
              std::string("TensorRT rejected preview feature: ") + name);
    };
    feature(PreviewFeature::kALIASED_PLUGIN_IO_10_03,
            "ALIASED_PLUGIN_IO_10_03");
    feature(PreviewFeature::kRUNTIME_ACTIVATION_RESIZE_10_10,
            "RUNTIME_ACTIVATION_RESIZE_10_10");
#if NV_TENSORRT_VERSION >= 101600
    feature(PreviewFeature::kMULTIDEVICE_RUNTIME_10_16,
            "MULTIDEVICE_RUNTIME_10_16");
#else
    require(!selected.count("MULTIDEVICE_RUNTIME_10_16"),
            "multi-device preview requires TensorRT 10.16 or later");
#endif
  }
  if (options.value("weight_streaming", false)) {
    require(options.at("strongly_typed").get<bool>(),
            "weight streaming requires a strongly typed network");
    config.setFlag(BuilderFlag::kWEIGHT_STREAMING);
  }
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
  const auto parser_options = options.find("parser");
  const bool configure_parser =
      parser_options != options.end() && !parser_options->is_null();
  if (configure_parser)
    apply_parser_options(*parser, *parser_options);
  auto save_report = [&](Json result) {
    if (configure_parser)
      result["onnx_parser"] = *parser_options;
    info = result.dump();
  };
  const std::string path = cfg.at("path");
  if (cfg.at("action") == "capability") {
    save_report(capability(*parser, source, path));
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
  Json diagnostics;
  if (options.contains("diagnostics") && !options.at("diagnostics").is_null())
    diagnostics = configure_diagnostics(*network, options.at("diagnostics"));
  std::vector<std::string> selected;
  if (options.contains("outputs") && !options.at("outputs").is_null())
    selected = modify_outputs(*network, options.at("outputs"));
  Json io;
  if (options.contains("io") && !options.at("io").is_null())
    io = configure_io(*network, options.at("io"));
  if (cfg.at("action") == "network") {
    auto result =
        network_info(*network, cfg.value("network_attributes", false));
    if (!selected.empty())
      result["selected_outputs"] = selected;
    if (!io.is_null())
      result["io_constraints"] = std::move(io);
    if (!diagnostics.is_null())
      result["diagnostics"] = std::move(diagnostics);
    save_report(std::move(result));
    return;
  }
  std::unique_ptr<Selector> selector;
  std::unique_ptr<Calibration> calibration;
  std::unique_ptr<ITimingCache> cache;
  std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
  require(config != nullptr, "cannot create builder configuration");
  configure(*config, options);
  const auto controls = options.find("controls");
  const bool use_controls = controls != options.end() && !controls->is_null();
  if (use_controls)
    apply_builder_controls(*config, *controls);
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
  if (!load_cache.empty() || options.at("collect_timing").get<bool>() ||
      (use_controls && controls->at("error_on_timing_cache_miss").get<bool>())) {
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
  Json result{
      {"size", plan->size()},
      {"weight_streaming", config->getFlag(BuilderFlag::kWEIGHT_STREAMING)},
      {"tactics", tactics},
      {"calibration", calibrated},
      {"num_layers", network->getNbLayers()},
      {"num_profiles", config->getNbOptimizationProfiles()}};
  if (options.contains("preview_features") &&
      !options.at("preview_features").is_null())
    result["preview_features"] = options.at("preview_features");
  if (use_controls)
    result["controls"] = *controls;
  if (!selected.empty())
    result["selected_outputs"] = selected;
  if (!io.is_null())
    result["io_constraints"] = std::move(io);
  if (!diagnostics.is_null())
    result["diagnostics"] = std::move(diagnostics);
  save_report(std::move(result));
}
} // namespace mtc

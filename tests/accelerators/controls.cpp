// SPDX-License-Identifier: Apache-2.0
// Exercise the builder dispatch against actual TensorRT enums on a CPU host.
#include "controls.hpp"
#include "parser.hpp"
#include <iostream>
#include <set>

using namespace nvinfer1;

namespace {
struct Parser {
  nvonnxparser::OnnxParserFlags flags{5};
  bool reject{false};
  void setFlags(nvonnxparser::OnnxParserFlags bits) { flags = bits; }
  void clearFlag(nvonnxparser::OnnxParserFlag flag) {
    if (!reject)
      flags &= ~(1U << static_cast<uint32_t>(flag));
  }
  nvonnxparser::OnnxParserFlags getFlags() const { return flags; }
};

void check_parser() {
  Parser parser;
  mtc::Json settings = {{"flags", mtc::Json::array()},
                        {"plugin_instancenorm", true}};
  mtc::apply_parser_options(parser, settings);
  mtc::require(parser.flags == 4, "unrelated parser defaults were lost");
  settings["flags"] = {"NATIVE_INSTANCENORM", "ENABLE_PLUGIN_OVERRIDE"};
  mtc::apply_parser_options(parser, settings);
  mtc::require(parser.flags == 8,
               "explicit parser flags were not applied first");
  parser.reject = true;
  try {
    mtc::apply_parser_options(parser, settings);
  } catch (const std::runtime_error &e) {
    mtc::require(std::string(e.what()).find("parser flags") !=
                     std::string::npos,
                 "wrong parser error");
    return;
  }
  throw std::runtime_error("parser rejection was ignored");
}

struct Recorder {
  int32_t streams{-1};
  TacticSources sources{0};
  bool touched{false};
  bool reject{false};
  TilingOptimizationLevel tiling{TilingOptimizationLevel::kNONE};
  HardwareCompatibilityLevel compatibility{HardwareCompatibilityLevel::kNONE};
  std::set<BuilderFlag> flags;

  void setMaxAuxStreams(int32_t n) { streams = n; }
  int32_t getMaxAuxStreams() const { return streams; }
  bool setTacticSources(TacticSources mask) {
    touched = true;
    sources = mask;
    return !reject;
  }
  TacticSources getTacticSources() const { return sources; }
  void setHardwareCompatibilityLevel(HardwareCompatibilityLevel level) {
    compatibility = level;
  }
  HardwareCompatibilityLevel getHardwareCompatibilityLevel() const {
    return compatibility;
  }
  bool setTilingOptimizationLevel(TilingOptimizationLevel level) {
    tiling = level;
    return true;
  }
  TilingOptimizationLevel getTilingOptimizationLevel() const { return tiling; }
  void setFlag(BuilderFlag flag) { flags.insert(flag); }
  bool getFlag(BuilderFlag flag) const { return flags.count(flag) != 0; }
};

void check() {
  mtc::Json options = {{"fp8", false},
                       {"direct_io", false},
                       {"exclude_lean_runtime", false},
                       {"error_on_timing_cache_miss", false},
                       {"disable_compilation_cache", false}};
  Recorder recorder;
  mtc::apply_builder_controls(recorder, options);
  mtc::require(recorder.streams == -1 && !recorder.touched &&
                   recorder.flags.empty(),
               "default options mutated the builder");
  options["tactic_sources"] = mtc::Json::array();
  mtc::apply_builder_controls(recorder, options);
  mtc::require(recorder.touched && !recorder.sources,
               "explicitly empty mask was ignored");
  options["tactic_sources"] = {"JIT_CONVOLUTIONS", "EDGE_MASK_CONVOLUTIONS"};
  options["max_aux_streams"] = 0;
  options["tiling_optimization_level"] = "MODERATE";
  options["hardware_compatibility_level"] = "SAME_COMPUTE_CAPABILITY";
  options["direct_io"] = true;
  options["exclude_lean_runtime"] = true;
  options["error_on_timing_cache_miss"] = true;
  options["disable_compilation_cache"] = true;
  options["fp8"] = true;
  mtc::apply_builder_controls(recorder, options);
  mtc::require(recorder.streams == 0 && recorder.sources == 24 &&
                   recorder.tiling == TilingOptimizationLevel::kMODERATE &&
                   recorder.compatibility ==
                       HardwareCompatibilityLevel::kSAME_COMPUTE_CAPABILITY,
               "builder values differ");
  const std::set<BuilderFlag> expected{BuilderFlag::kFP8,
                                       BuilderFlag::kDIRECT_IO,
                                       BuilderFlag::kEXCLUDE_LEAN_RUNTIME,
                                       BuilderFlag::kERROR_ON_TIMING_CACHE_MISS,
                                       BuilderFlag::kDISABLE_COMPILATION_CACHE};
  mtc::require(recorder.flags == expected, "builder flags differ");
  recorder.reject = true;
  try {
    mtc::apply_builder_controls(recorder, options);
  } catch (const std::runtime_error &e) {
    mtc::require(std::string(e.what()).find("tactic sources") !=
                     std::string::npos,
                 "wrong builder error");
    return;
  }
  throw std::runtime_error("builder rejection was ignored");
}
} // namespace

int main() {
  try {
    check();
    check_parser();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}

// SPDX-License-Identifier: Apache-2.0
#include "../../backend/trt/native/outputs.hpp"

#include <cassert>
#include <iostream>

using mtc::OutputPort;
using mtc::OutputRules;
using Names = std::vector<std::string>;

int main() {
  const std::vector<OutputPort> ports{
      {"weights", "CONSTANT", false},     {"dimensions", "SHAPE", false},
      {"scores/甲", "ACTIVATION", false}, {"scores/b", "ACTIVATION", false},
      {"hidden", "ELEMENTWISE", true},    {"last", "LOOP_OUTPUT", false},
      {"scores/out", "REDUCE", false},
  };
  const Names original{"scores/out", "last"};
  const auto run = [&](const OutputRules &rules) {
    return mtc::select_outputs(ports, original, rules);
  };
  const auto reject = [&](const OutputRules &rules) {
    try {
      run(rules);
    } catch (const std::runtime_error &) {
      return;
    }
    assert(false && "invalid output selection succeeded");
  };
  const auto before = uselocale(nullptr);
  assert(run({true, {}, {}, {}}) ==
         Names({"scores/甲", "scores/b", "last", "scores/out"}));
  assert(run({false, {"scores/?", "scores/b"}, {}, {}}) ==
         Names({"scores/甲", "scores/b"}));
  assert(run({false, {"last", "scores/*"}, {}, {"scores/[a-z]"}}) ==
         Names({"last", "scores/甲", "scores/out"}));
  assert(run({false, {}, {"REDUCE", "ACTIVATION", "REDUCE"}, {}}) ==
         Names({"scores/out", "scores/甲", "scores/b"}));
  assert(run({false, {}, {}, {"*/out"}}) == Names({"last"}));
  assert(run({false, {"weights"}, {}, {}}) == Names({"weights"}));
  reject({false, {"hidden"}, {}, {}});
  reject({false, {}, {"UNKNOWN"}, {}});
  reject({false, {"unknown"}, {}, {}});
  reject({false, {"nothing*"}, {}, {}});
  reject({false, {}, {}, {"*"}});
  reject({false, {}, {}, {"unknown"}});
  assert(uselocale(nullptr) == before);
  std::cout << "TensorRT output names, types, nesting and exclusions passed\n";
}

// SPDX-License-Identifier: Apache-2.0
#include "../../backend/trt/native/debug_values.hpp"
#include <cassert>
#include <iostream>
#include <limits>

template <typename F> static void rejects(F attempt) {
  try {
    attempt();
    assert(false);
  } catch (const std::runtime_error &) {
  }
}

int main() {
  mtc::DebugValues values;
  values.reset(32);
  auto &a = values.prepare("a", "float32", {2, 3}, 4);
  assert(a.data.size() == 24);
  a.data[0] = 17;
  values.prepare("b", "int64", {}, 8);
  assert(values.count() == 2 && values.bytes() == 32);
  rejects([&] { values.prepare("c", "bool", {}, 1); });
  rejects([&] { values.prepare("a", "float32", {2, 4}, 4); });
  assert(values.at(0).data[0] == 17 && values.bytes() == 32);
  // Repeated names preserve order and release the previous shape and data.
  values.prepare("a", "int8", {1}, 1);
  values.prepare("c", "float16", {2, 5}, 2);
  assert(values.bytes() == 29 && values.count() == 3);
  assert(values.at(0).name == "a" && values.at(0).dtype == "int8");
  assert(values.at(1).name == "b" && values.at(2).name == "c");
  values.prepare("c", "float32", {INT32_MAX, INT32_MAX, 0}, 4);
  assert(values.bytes() == 9 && values.at(2).data.empty());
  rejects([&] { values.prepare("a", "float32", {0, -1}, 4); });
  rejects([&] { values.prepare("a", "float32", {INT32_MAX, INT32_MAX}, 4); });
  rejects(
      [&] { values.prepare("a", "float32", std::vector<int32_t>(9, 1), 4); });
  rejects([&] { values.prepare("", "int8", {1}, 1); });
  rejects([&] { values.prepare(std::string(4097, 'a'), "int8", {1}, 1); });
  values.reset(0);
  assert(values.count() == 0 && values.bytes() == 0);
  rejects([&] { values.prepare("a", "float32", {0}, 4); });
  values.reset(1);
  for (int i = 0; i < 4096; ++i)
    values.prepare(std::to_string(i), "int8", {0}, 1);
  rejects([&] { values.prepare("overflow", "int8", {0}, 1); });
  values.reset(1);
  values.prepare("one", "int8", {}, 1);
  assert(values.at(0).name == "one" && values.bytes() == 1);
  std::cout << "TensorRT debug tensor sizes, replacement and iteration reset "
               "passed\n";
}

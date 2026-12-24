// SPDX-License-Identifier: Apache-2.0
//
// Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Adapted from Polygraphy backend/trt/util.py output marking. Resolve names
// in graph order, before mutating the SDK network. No CUDA dependency.
#pragma once

#include <fnmatch.h>
#include <locale.h>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace mtc {

struct OutputPort {
  std::string name;
  std::string type;
  bool nested;
};

struct OutputRules {
  bool all;
  std::vector<std::string> names, types, exclude;
};

// fnmatch uses the thread's locale for '?' and character ranges. A Python
// plugin host may already have set its own locale. Never change the global
// one and restore the caller's thread locale on all return paths.
class PatternLocale {
  locale_t local_{newlocale(LC_CTYPE_MASK, "C.UTF-8", nullptr)};
  locale_t previous_{};

public:
  PatternLocale() {
    if (local_)
      previous_ = uselocale(local_);
  }
  PatternLocale(const PatternLocale &) = delete;
  PatternLocale &operator=(const PatternLocale &) = delete;
  ~PatternLocale() {
    if (previous_)
      uselocale(previous_);
    if (local_)
      freelocale(local_);
  }
};

inline std::vector<std::string>
select_outputs(const std::vector<OutputPort> &ports,
               const std::vector<std::string> &original,
               const OutputRules &rules) {
  std::vector<std::string> selected;
  std::unordered_set<std::string> known, nested, included, excluded;
  for (const auto &port : ports) {
    if (!known.insert(port.name).second)
      throw std::runtime_error("duplicate TensorRT tensor: " + port.name);
    if (port.nested)
      nested.insert(port.name);
  }
  auto include = [&](const std::string &name) {
    if (included.insert(name).second)
      selected.push_back(name);
  };
  auto expand = [&](const auto &patterns, auto accept) {
    for (const auto &pattern : patterns) {
      if (pattern.find_first_of("*?[") == std::string::npos) {
        if (!known.count(pattern))
          throw std::runtime_error("unknown TensorRT output: " + pattern);
        accept(pattern);
      } else {
        PatternLocale locale;
        for (const auto &port : ports) {
          if (fnmatch(pattern.c_str(), port.name.c_str(), FNM_NOESCAPE) == 0)
            accept(port.name);
        }
      }
    }
  };

  if (rules.all) {
    for (const auto &port : ports) {
      if (!port.nested && port.type != "SHAPE" && port.type != "CONSTANT")
        include(port.name);
    }
  } else if (!rules.types.empty()) {
    for (const auto &type : rules.types) {
      bool found = false;
      for (const auto &port : ports) {
        if (port.type == type) {
          found = true;
          include(port.name);
        }
      }
      if (!found)
        throw std::runtime_error("no TensorRT layer outputs of type " + type);
    }
  } else if (!rules.names.empty()) {
    expand(rules.names, include);
  } else {
    for (const auto &name : original)
      include(name);
  }

  expand(rules.exclude, [&](const auto &name) { excluded.insert(name); });
  std::vector<std::string> result;
  for (const auto &name : selected) {
    if (excluded.count(name))
      continue;
    if (nested.count(name))
      throw std::runtime_error("cannot mark an internal control-flow tensor: " +
                               name);
    if (!known.count(name))
      throw std::runtime_error("unknown TensorRT output: " + name);
    result.push_back(name);
  }
  if (result.empty())
    throw std::runtime_error("no TensorRT outputs selected");
  return result;
}

} // namespace mtc

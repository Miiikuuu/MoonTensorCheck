// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/onnx/util.py output marking. Perform
// wildcard expansion on Unicode characters, not UTF-16 code units.

///|
fn match_symbol(
  pattern : Array[Char],
  start : Int32,
  c : Char,
) -> (Bool, Int32) {
  let first = pattern[start]
  if first != '[' {
    return (first == '?' || first == c, start + 1)
  }
  let negated = pattern.get(start + 1) == Some('!')
  let mut i = if negated { start + 2 } else { start + 1 }
  let mut matched = false
  let mut have_item = false
  while i < pattern.length() {
    if have_item && pattern[i] == ']' {
      return (matched != negated, i + 1)
    }
    if i + 2 < pattern.length() &&
      pattern[i + 1] == '-' &&
      pattern[i + 2] != ']' {
      matched = matched || (pattern[i] <= c && c <= pattern[i + 2])
      i += 3
    } else {
      matched = matched || pattern[i] == c
      i += 1
    }
    have_item = true
  }
  (c == '[', start + 1)
}

///|
fn glob(pattern : Array[Char], name : String) -> Bool {
  let text = name.iter().collect()
  let mut last_star = -1
  let mut retry = 0
  let mut p = 0
  let mut i = 0
  while i < text.length() {
    if p < pattern.length() {
      if pattern[p] == '*' {
        last_star = p
        retry = i
        p += 1
        continue
      }
      let (ok, next) = match_symbol(pattern, p, text[i])
      if ok {
        i += 1
        p = next
        continue
      }
    }
    if last_star < 0 {
      return false
    }
    retry += 1
    i = retry
    p = last_star + 1
  }
  while p < pattern.length() && pattern[p] == '*' {
    p += 1
  }
  p == pattern.length()
}

///|
fn expand_outputs(
  patterns : Array[String],
  candidates : Array[String],
) -> Array[String] {
  let result = Map([])
  for pattern in patterns {
    if pattern.contains_any(chars="*?[") {
      let chars = pattern.iter().collect()
      for name in candidates {
        if glob(chars, name) {
          result[name] = true
        }
      }
    } else {
      result[pattern] = true
    }
  }
  result.keys().collect()
}

///|
/// Select model outputs by ordered names, wildcards or operator types.
/// Patterns expand in graph order and omit Constant nodes and empty optional
/// ports. Operator requests are case-insensitive. A selection with no
/// results or an unknown operator is an error.
pub fn Model::select_outputs(
  self : Model,
  names? : Array[String],
  types~ : Array[String] = [],
  exclude~ : Array[String] = [],
) -> Array[String] raise @mtc.InputError {
  let candidates = []
  for n in self.info.nodes {
    if n.op != "Constant" {
      for key in n.outputs {
        if !key.is_empty() {
          candidates.push(key)
        }
      }
    }
  }
  let selected = if !types.is_empty() {
    guard names is None else {
      raise @mtc.InvalidInput("choose outputs by names or operator types")
    }
    let result = Map([])
    for op in types {
      let mut found = false
      let lower = op.to_lower()
      for n in self.info.nodes {
        if n.op.to_lower() == lower {
          found = true
          for name in n.outputs {
            if !name.is_empty() {
              result[name] = true
            }
          }
        }
      }
      guard found else {
        raise @mtc.InvalidInput("no nodes with operator '\{op}'")
      }
    }
    result.keys().collect()
  } else {
    match names {
      None => self.info.outputs.iter().map(x => x.name).collect()
      Some(["mark", "all"]) => candidates
      Some(patterns) => expand_outputs(patterns, candidates)
    }
  }
  let symbols = self.names()
  ensure_known(selected, symbols)
  let omitted = expand_outputs(exclude, candidates)
  ensure_known(omitted, symbols)
  let drops = Map([])
  for name in omitted {
    drops[name] = true
  }
  let outputs = selected.filter(n => !drops.contains(n))
  guard !outputs.is_empty() else {
    raise @mtc.InvalidInput("no outputs selected")
  }
  outputs
}

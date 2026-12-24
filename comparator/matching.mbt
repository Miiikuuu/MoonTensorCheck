// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy comparator/compare.py default_find_output_func
// and util/util.py find_str_in_iterable and try_match_shape. Keep a strict,
// one-to-one audit of missing and unexpected outputs in all modes.

///|
/// Exact names are the default. Explicit maps reference names to observed
/// names and leaves unspecified names unchanged. Polygraphy first looks for
/// a case-insensitive substring in either direction, then the same position.
/// Exact matches take priority over either fallback.
pub(all) enum NameMatching {
  Exact
  Explicit(Map[String, String])
  Polygraphy
}

///|
/// Optional output alignment for a comparison. When check_shapes is false,
/// equal-size outputs can be transposed or reshaped into reference order.
pub(all) struct Matching {
  names : NameMatching
  check_shapes : Bool
}

///|
/// Select output matching rules. No payload is read until comparison.
pub fn matching(
  names~ : NameMatching = Exact,
  check_shapes~ : Bool = true,
) -> Matching {
  { names, check_shapes, }
}

///|
/// How the original candidate was matched. Samples and error coordinates
/// always use reference order. permutation lists source axes in output order.
#derive(ToJson, FromJson)
pub struct Alignment {
  actual_name : String
  matched_by : String
  shape_action : String
  permutation : Array[Int32]?
}

///|
priv struct NamePlan {
  pairs : Map[String, (String, String)]
  used : Map[String, Bool]
}

///|
fn NamePlan::insert(
  self : NamePlan,
  reference : String,
  actual : String,
  strategy : String,
) -> Unit {
  self.pairs[reference] = (actual, strategy)
  self.used[actual] = true
}

///|
fn explicit_names(
  reference : Tensors,
  actual : Tensors,
  aliases : Map[String, String],
) -> NamePlan raise InputError {
  let plan : NamePlan = { pairs: Map([]), used: Map([]), }
  for source, target in aliases {
    reference.require_name(source, "match-output")
    guard actual.entries.contains(target) else {
      raise InvalidInput("match-output: unknown actual tensor \{target}")
    }
  }
  for name, _ in reference.entries {
    let target = aliases.get(name).unwrap_or(name)
    if actual.entries.contains(target) {
      guard !plan.used.contains(target) else {
        raise InvalidInput("match-output: multiple references select \{target}")
      }
      plan.insert(
        name,
        target,
        if name == target {
          "exact"
        } else {
          "explicit"
        },
      )
    }
  }
  plan
}

///|
fn heuristic_names(reference : Tensors, actual : Tensors) -> NamePlan {
  let plan : NamePlan = { pairs: Map([]), used: Map([]), }
  let candidates = actual.entries.keys().collect()
  let lower = candidates.map(s => s.to_lower())
  let mut index = 0
  for name, _ in reference.entries {
    if actual.entries.contains(name) {
      plan.insert(name, name, "exact")
    } else {
      let key = name.to_lower()
      let found = for i, other in lower {
        if key.contains(other) || other.contains(key) {
          break Some((candidates[i], "substring"))
        }
      } nobreak {
        candidates.get(index).map(s => (s, "position"))
      }
      // Reserve exact names even if their reference appears later. Do not
      // silently reuse one observed tensor for two different outputs.
      if found is Some((target, strategy)) &&
        !reference.entries.contains(target) &&
        !plan.used.contains(target) {
        plan.insert(name, target, strategy)
      }
    }
    index += 1
  }
  plan
}

///|
fn plan_names(
  reference : Tensors,
  actual : Tensors,
  policy : Matching?,
) -> NamePlan? raise InputError {
  match policy {
    Some({ names: Explicit(names), .. }) =>
      Some(explicit_names(reference, actual, names))
    Some({ names: Polygraphy, .. }) => Some(heuristic_names(reference, actual))
    _ => None
  }
}

///|
// Consume equal extents in their original order. Repeated dimensions must
// not cause an axis to be selected twice.
fn matching_axes(
  source : ReadOnlyArray[Int32],
  target : ReadOnlyArray[Int32],
) -> Array[Int32]? {
  if source.length() != target.length() {
    return None
  }
  let available : Map[Int32, Array[Int32]] = Map([])
  for i = source.length() - 1; i >= 0; i = i - 1 {
    let size = source[i]
    if !available.contains(size) {
      available[size] = []
    }
    available[size].push(i)
  }
  let order = Array(capacity=target.length())
  for size in target {
    guard available.get(size) is Some(axes) && axes.pop() is Some(axis) else {
      return None
    }
    order.push(axis)
  }
  Some(order)
}

///|
fn align_candidate(
  reference : Tensor,
  actual : Tensor,
  strategy : String,
  relaxed : Bool,
) -> (Tensor?, Alignment?) {
  if strategy == "exact" {
    if reference.shape == actual.shape {
      return (Some(actual), None)
    }
    if !relaxed {
      return (None, None)
    }
  }
  let alignment : Alignment = {
    actual_name: actual.name,
    matched_by: strategy,
    shape_action: "exact",
    permutation: None,
  }
  if reference.shape == actual.shape {
    return (Some(actual), Some(alignment))
  }
  if !relaxed || reference.data.length() != actual.data.length() {
    return (None, Some({ ..alignment, shape_action: "mismatch", }))
  }
  if matching_axes(actual.shape, reference.shape) is Some(axes) {
    return (
      Some(actual),
      Some({ ..alignment, shape_action: "transpose", permutation: Some(axes), }),
    )
  }
  (
    Some({ ..actual, shape: reference.shape, }),
    Some({ ..alignment, shape_action: "reshape", }),
  )
}

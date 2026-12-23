// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/debug/subtool/precision.py. Search only
// eligible layers, check the zero-override baseline and handle all-pass
// and all-fail boundaries explicitly.

///|
/// One-dimensional search over a prefix or suffix of eligible layers.
struct PrecisionSearch {
  layers : ReadOnlyArray[String]
  linear : Bool
  reverse : Bool
  mut low : Int32
  mut high : Int32
  mut current : Int32?
}

///|
/// Create a precision search. Bisection assumes that increasing the number
/// of high-precision layers cannot turn a passing result into a failure.
pub fn precision_search(
  layers : ArrayView[String],
  linear~ : Bool = false,
  reverse~ : Bool = false,
) -> PrecisionSearch raise @mtc.InputError {
  guard !layers.is_empty() else {
    raise @mtc.InvalidInput("no eligible layers to mark for precision")
  }
  let names = Map([])
  for name in layers {
    guard !name.is_blank() && !names.contains(name) else {
      raise @mtc.InvalidInput("expected unique, nonempty TensorRT layer names")
    }
    names[name] = true
  }
  {
    layers: ReadOnlyArray::from_array(layers.to_owned()),
    linear,
    reverse,
    low: -1,
    high: layers.length() + 1,
    current: Some(0),
  }
}

///|
fn PrecisionSearch::selected(
  self : PrecisionSearch,
  n : Int32,
) -> Array[String] {
  let start = if self.reverse { self.layers.length() - n } else { 0 }
  Array::makei(n, i => self.layers[start + i])
}

///|
/// Get the next list of layer names to mark. None indicates completion.
pub fn PrecisionSearch::candidate(self : PrecisionSearch) -> Array[String]? {
  self.current.map(n => self.selected(n))
}

///|
/// Record an observed verdict for the current selection.
pub fn PrecisionSearch::advance(
  self : PrecisionSearch,
  success : Bool,
) -> Unit raise @mtc.InputError {
  guard self.current is Some(n) else {
    raise @mtc.InvalidInput("precision search already finished")
  }
  if success {
    self.high = n
  } else {
    self.low = n
  }
  self.current = if self.high - self.low <= 1 || (success && self.linear) {
    None
  } else if self.linear {
    Some(n + 1)
  } else if self.high > self.layers.length() {
    Some(self.layers.length())
  } else {
    Some(self.low + (self.high - self.low) / 2)
  }
}

///|
/// The shortest passing selection observed so far. None means no pass.
pub fn PrecisionSearch::best(self : PrecisionSearch) -> Array[String]? {
  if self.high <= self.layers.length() {
    Some(self.selected(self.high))
  } else {
    None
  }
}

///|
/// Layer selection and independently rebuilt, rechecked candidate.
pub struct Selection {
  layers : Array[String]
  candidate : Bytes
}

///|
/// Build just the candidates needed by the search. Fingerprint the inputs
/// and settings that control the build. Engine bytes can vary between builds.
pub async fn Session::precision(
  self : Session,
  search : PrecisionSearch,
  prepare : (Array[String]) -> Trial raise @mtc.InputError,
  fingerprint~ : String,
) -> Selection {
  guard !fingerprint.is_blank() else {
    raise @mtc.InvalidInput("expected a build fingerprint")
  }
  let mut index = 0
  fn state(selected : Array[String]) -> Map[String, Json] {
    { "build": @json.to_json(fingerprint), "layers": @json.to_json(selected) }
  }
  while search.candidate() is Some(selected) {
    let (step, _) = self.execute_step(
      index,
      "precision",
      Some(() => prepare(selected)),
      state(selected),
      num_nodes=selected.length(),
    )
    search.advance(step.success)
    index += 1
  }
  guard search.best() is Some(layers) else {
    raise @mtc.InvalidInput("no precision configuration passed the check")
  }
  let (verdict, data) = self.execute_step(
    index,
    "verify_precision",
    Some(() => prepare(layers)),
    state(layers),
    num_nodes=layers.length(),
    force=true,
  )
  guard verdict.success && data is Some(candidate) else {
    raise @mtc.InvalidInput("precision configuration failed revalidation")
  }
  { layers, candidate, }
}

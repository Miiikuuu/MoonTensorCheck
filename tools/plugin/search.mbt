// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/plugin/subtool/autotuner/optimization_strategy.py.
// Enumerate lazily to bound memory even for hundreds of candidate plugins.

///|
/// One search over individual plugin occurrences. The unmodified model is
/// always the first candidate and remains the fallback on errors or ties.
struct Search {
  patterns : Array[(Replacement, Int32)]
  mask : FixedArray[Bool]
  greedy : Bool
  budget : Int32
  threshold : Double
  baseline : Double
  mut best : Array[Int32]
  mut latency : Double
  mut pending : Array[Int32]?
  mut tested : Int32
  mut done : Bool
}

///|
/// Start with a measured baseline. The budget includes the baseline.
/// Exhaustive mode can stop after exceeding a fractional speed target.
/// Set threshold to zero to disable early termination.
pub fn search(
  candidates : ArrayView[Replacement],
  baseline_ms~ : Double,
  mode~ : String = "greedy",
  max_combinations~ : Int32 = 1000,
  threshold~ : Double = 0.1,
) -> Search raise @mtc.InputError {
  guard mode is ("greedy" | "exhaustive") &&
    max_combinations > 0 &&
    threshold.is_finite() &&
    threshold >= 0 &&
    threshold <= 1 &&
    baseline_ms.is_finite() &&
    baseline_ms >= 0 else {
    raise @mtc.InvalidInput(
      "invalid plugin search mode, budget, threshold or baseline",
    )
  }
  let names = Map([])
  let patterns = []
  for item in candidates {
    guard !names.contains(item.name) else {
      raise @mtc.InvalidInput("duplicate plugin in search: \{item.name}")
    }
    names[item.name] = true
    item.validate()
    for index in 0..<item.instances.length() {
      patterns.push((item, index))
    }
  }
  {
    patterns,
    mask: FixedArray::make(patterns.length(), false),
    greedy: mode == "greedy",
    budget: max_combinations,
    threshold,
    baseline: baseline_ms,
    best: [],
    latency: baseline_ms,
    pending: None,
    tested: 1,
    done: false,
  }
}

///|
// Restore one config entry per plugin, retaining the original order.
// Greedy and exhaustive masks both produce ascending indices.
fn Search::group(self : Search, indices : Array[Int32]) -> Array[Replacement] {
  let result : Array[Replacement] = []
  for i in indices {
    let (item, index) = self.patterns[i]
    if result.is_empty() || result[result.length() - 1].name != item.name {
      result.push({ ..item, instances: [], })
    }
    result[result.length() - 1].instances.push(item.instances[index])
  }
  result
}

///|
/// Request a candidate. Each occurrence can be selected independently.
/// Supply a verdict before asking for the next one.
pub fn Search::next(self : Search) -> Array[Replacement]? raise @mtc.InputError {
  guard self.pending is None else {
    raise @mtc.InvalidInput("missing plugin search verdict")
  }
  if self.done || self.tested >= self.budget {
    return None
  }
  let selected = if self.greedy {
    if self.tested > self.patterns.length() {
      return None
    }
    let items = self.best.copy()
    items.push(self.tested - 1)
    items
  } else {
    let mut i = 0
    while i < self.mask.length() && self.mask[i] {
      self.mask[i] = false
      i += 1
    }
    if i == self.mask.length() {
      self.done = true
      return None
    }
    self.mask[i] = true
    let items = []
    for j, enabled in self.mask {
      if enabled {
        items.push(j)
      }
    }
    items
  }
  self.pending = Some(selected)
  Some(self.group(selected))
}

///|
/// Record a latency in milliseconds. Pass None on validation or execution
/// failure. Return true only when this is the best verified model so far.
pub fn Search::record(
  self : Search,
  latency_ms : Double?,
) -> Bool raise @mtc.InputError {
  guard self.pending is Some(candidate) else {
    raise @mtc.InvalidInput("unexpected plugin search verdict")
  }
  if latency_ms is Some(ms) && (!ms.is_finite() || ms < 0) {
    raise @mtc.InvalidInput("expected a finite non-negative latency")
  }
  self.pending = None
  self.tested += 1
  if latency_ms is Some(ms) && ms < self.latency {
    self.latency = ms
    self.best = candidate
    if !self.greedy && self.threshold > 0 && self.improvement() > self.threshold {
      self.done = true
    }
    return true
  }
  false
}

///|
/// Best selection so far, empty when the original graph was fastest.
pub fn Search::selected(self : Search) -> Array[Replacement] {
  self.group(self.best)
}

///|
/// Number of tested combinations including the baseline.
pub fn Search::count(self : Search) -> Int32 {
  self.tested
}

///|
/// Best median latency in milliseconds.
pub fn Search::best_ms(self : Search) -> Double {
  self.latency
}

///|
/// Fraction of the initial latency saved by the best verified candidate.
pub fn Search::improvement(self : Search) -> Double {
  if self.baseline == 0.0 {
    0.0
  } else {
    (self.baseline - self.latency) / self.baseline
  }
}

// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy AccuracyResult.average_results in struct.py.
// Reject inconsistent options rather than assuming the first setting applies.

///|
/// Per-output score or independent absolute and relative averages. Each
/// iteration that includes this output has the same weight.
#derive(ToJson, FromJson)
pub struct Average {
  name : String
  count : Int32
  passed : Bool
  metric : MetricDecision?
  decision : Decision?
  atol : Double?
  rtol : Double?
}

///|
/// Compensate for cancellation while keeping IEEE infinity and NaN behavior.
priv struct Sum {
  mut value : Double
  mut correction : Double
}

///|
fn Sum::add(self : Sum, x : Double) -> Unit {
  let a = self.value
  let t = a + x
  if t.is_finite() {
    self.correction += if a.abs() >= x.abs() { a - t + x } else { x - t + a }
  } else {
    self.correction = 0
  }
  self.value = t
}

///|
fn Sum::mean(self : Sum, count : Int32) -> Double {
  (self.value + self.correction) / count.to_double()
}

///|
priv struct Totals {
  mut count : Int32
  actual_name : String
  first : Average
  primary : Sum
  secondary : Sum
}

///|
fn effective(named : Double?, fallback : Double?) -> Double? {
  if named is Some(_) {
    named
  } else {
    fallback
  }
}

///|
fn average_results(rows : Array[Comparison]) -> Array[Average] raise InputError {
  let outputs : Map[String, Totals] = Map([])
  for row in rows {
    for check in row.checks {
      add_to_average(
        outputs,
        check.name,
        check.alignment.map(a => a.actual_name).unwrap_or(check.name),
        check.metric,
        check.decision(),
        effective(check.atol, row.atol),
        effective(check.rtol, row.rtol),
      )
    }
  }
  finish_averages(outputs)
}

///|
// Use the same per-output invariants and compensated sums for live checks
// and saved scores, without rebuilding a full comparison for each sample.
fn add_to_average(
  outputs : Map[String, Totals],
  name : String,
  actual_name : String,
  metric : MetricDecision?,
  decision : Decision?,
  atol : Double?,
  rtol : Double?,
) -> Unit raise InputError {
  if !outputs.contains(name) {
    outputs[name] = {
      count: 0,
      actual_name,
      first: { name, count: 0, passed: false, metric, decision, atol, rtol, },
      primary: { value: 0, correction: 0, },
      secondary: { value: 0, correction: 0, },
    }
  }
  let t = outputs[name]
  guard t.actual_name == actual_name else {
    raise InvalidInput(
      "\{name}: averaging requires the same matched output at every iteration",
    )
  }
  t.count += 1
  match (metric, decision, t.first.metric, t.first.decision) {
    (Some(m), None, Some(first), None) if m.metric == first.metric &&
      m.threshold == first.threshold => t.primary.add(m.value)
    (None, Some(d), None, Some(first)) if d.check_error_stat ==
      first.check_error_stat &&
      d.error_quantile == first.error_quantile &&
      atol == t.first.atol &&
      rtol == t.first.rtol &&
      atol is Some(_) &&
      rtol is Some(_) => {
      t.primary.add(d.abs_diff)
      t.secondary.add(d.rel_diff)
    }
    _ =>
      raise InvalidInput(
        "\{name}: averaging requires a consistent scalar metric or non-elementwise error statistic for every comparison",
      )
  }
}

///|
fn finish_averages(outputs : Map[String, Totals]) -> Array[Average] {
  let results = []
  for _, t in outputs {
    let first = t.first
    let count = t.count
    let value = t.primary.mean(count)
    if first.metric is Some(m) {
      let passed = metric_passed(m.metric, value, m.threshold)
      results.push({
        ..first,
        count,
        passed,
        metric: Some({ ..m, value, passed, }),
      })
    } else {
      let d = first.decision.unwrap()
      let rel_diff = t.secondary.mean(count)
      let passed = value <= first.atol.unwrap() ||
        rel_diff <= first.rtol.unwrap()
      results.push({
        ..first,
        count,
        passed,
        decision: Some({ ..d, abs_diff: value, rel_diff, passed, }),
      })
    }
  }
  results
}

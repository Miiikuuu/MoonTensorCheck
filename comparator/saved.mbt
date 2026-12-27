// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy OutputCompareResult and AccuracyResults.
// Explicitly distinguish available statistics from element-level diagnostics.

///|
/// Stored absolute/relative error pairs by statistic. The original quantile
/// level can be unknown in Polygraphy JSON. The saved verdict is only needed
/// to replay an elementwise check with its original bounds.
#derive(ToJson, FromJson)
pub(all) struct ErrorSummary {
  values : Map[String, (Double, Double)]
  error_quantile : Double?
  check_error_stat : String
  atol : Double
  rtol : Double
  passed : Bool
}

///|
/// A metric name, score and threshold, saved error statistics, or a verdict
/// without numerical evidence (e.g. a missing output or rank comparison).
pub(all) enum SavedScore {
  Scalar(String, Double, Double)
  Errors(ErrorSummary)
  Verdict(Bool)
}

///|
/// Measurements in iteration and output order for one pair of runners.
pub(all) struct SavedPair {
  reference_index : Int32
  actual_index : Int32
  reference : String
  actual : String
  iterations : Array[Map[String, SavedScore]]
}

///|
/// One saved comparison function's results, without tensor payloads.
pub(all) struct SavedAccuracy {
  aggregation : String
  pairs : Array[SavedPair]
}

///|
/// Return the scalar decision from a raw comparison or a saved summary.
pub fn Check::decision(self : Check) -> Decision? {
  if self.stats is Some(stats) {
    return stats.decision
  }
  guard self.summary is Some(s) else { return None }
  s.decision()
}

///|
fn ErrorSummary::decision(s : ErrorSummary) -> Decision? {
  guard s.values.get(s.check_error_stat) is Some((abs_diff, rel_diff)) else {
    return None
  }
  Some({
    check_error_stat: s.check_error_stat,
    error_quantile: if s.check_error_stat == "quantile" {
      s.error_quantile
    } else {
      None
    },
    abs_diff,
    rel_diff,
    passed: abs_diff <= s.atol || rel_diff <= s.rtol,
  })
}

///|
fn compact_check(
  check : Check,
  row : Comparison,
) -> SavedScore raise InputError {
  if check.metric is Some(m) {
    return Scalar(m.metric, m.value, m.threshold)
  }
  if check.summary is Some(s) {
    return Errors(s)
  }
  guard check.stats is Some(s) else { return Verdict(check.status == PASS) }
  guard effective(check.atol, row.atol) is Some(atol) &&
    effective(check.rtol, row.rtol) is Some(rtol) else {
    raise InvalidInput("\{check.name}: missing tolerances")
  }
  let values = Map([])
  // Diagnostic maxima skip NaN values. A scalar maximum must propagate
  // them, including Inf/Inf relative errors. Never infer it from a partial
  // diagnostic when infinities were present.
  if s.nan_pairs > 0 {
    values["max"] = (@double.not_a_number, @double.not_a_number)
  } else if s.inf_pairs == 0 {
    if s.count == 0 {
      values["max"] = (0.0, 0.0)
    } else if s.max_abs_diff is Some(a) && s.max_rel_diff is Some(r) {
      values["max"] = (a, r)
    }
  }
  let mut stat = "elemwise"
  let mut level = None
  if s.decision is Some(d) {
    stat = d.check_error_stat
    level = d.error_quantile
    values[stat] = (d.abs_diff, d.rel_diff)
  }
  Errors({
    values,
    error_quantile: level,
    check_error_stat: stat,
    atol,
    rtol,
    passed: check.status == PASS,
  })
}

///|
/// Extract the scores from an existing report. Truncated fail-fast reports
/// never represent a complete run and cannot be used to approve one.
pub fn saved_accuracy(
  report : AccuracyResult,
) -> SavedAccuracy raise InputError {
  guard !report.stopped_early else {
    raise InvalidInput("cannot reuse incomplete fail-fast results")
  }
  let pairs = report.pairs.map(pair => {
    let iterations = pair.iterations.map(row => {
      let outputs = Map([])
      for check in row.checks {
        guard !outputs.contains(check.name) else {
          raise InvalidInput("duplicate saved output: \{check.name}")
        }
        outputs[check.name] = compact_check(check, row)
      }
      outputs
    })
    SavedPair::{
      reference_index: pair.reference_index,
      actual_index: pair.actual_index,
      reference: pair.reference,
      actual: pair.actual,
      iterations,
    }
  })
  let saved : SavedAccuracy = { aggregation: report.aggregation, pairs, }
  saved.validate()
  saved
}

///|
/// Validate the layout and stored thresholds before evaluation or export.
pub fn SavedAccuracy::validate(self : SavedAccuracy) -> Unit raise InputError {
  guard self.aggregation is ("average" | "per_sample") && !self.pairs.is_empty() else {
    raise InvalidInput(
      "expected nonempty accuracy results and a valid aggregation",
    )
  }
  let pairs = Map([])
  let names = Map([])
  for pair in self.pairs {
    let key = (pair.reference_index, pair.actual_index)
    guard !pairs.contains(key) && key.0 != key.1 else {
      raise InvalidInput("invalid or duplicate saved runner pair")
    }
    pairs[key] = true
    for (index, name) in [(key.0, pair.reference), (key.1, pair.actual)] {
      guard index >= 0 &&
        !name.is_blank() &&
        names.get(index).unwrap_or(name) == name else {
        raise InvalidInput("invalid saved runner identity")
      }
      names[index] = name
    }
    guard !pair.iterations.is_empty() &&
      pair.iterations.length() == self.pairs[0].iterations.length() else {
      raise InvalidInput("expected aligned saved iterations")
    }
    for row in pair.iterations {
      guard !row.is_empty() else {
        raise InvalidInput("empty saved comparison")
      }
      for name, score in row {
        guard !name.is_blank() else {
          raise InvalidInput("blank saved output name")
        }
        score.validate()
      }
    }
  }
}

///|
fn SavedScore::validate(self : SavedScore) -> Unit raise InputError {
  match self {
    Verdict(_) => ()
    Scalar(metric, value, threshold) => {
      guard metric != "l2" || !(value < 0) else {
        raise InvalidInput("L2 distance cannot be negative")
      }
      check_metric_bound(metric, threshold)
    }
    Errors(s) => s.validate()
  }
}

///|
/// Build the same ordered checks as a live comparison from a callback's
/// measurements. Scalar verdicts are derived from the supplied bounds.
/// Retain a stored verdict only for elementwise checks and bare booleans.
pub fn from_scores(
  scores : Map[String, SavedScore],
) -> Comparison raise InputError {
  guard !scores.is_empty() else {
    raise InvalidInput("expected at least one comparison score")
  }
  let checks = []
  for name, score in scores {
    guard !name.is_blank() else {
      raise InvalidInput("comparison score names must be nonblank")
    }
    score.validate() catch {
      InvalidInput(message) => raise InvalidInput("\{name}: \{message}")
    }
    let output = score.inspect(name)
    let base = named_check(name, output.passed)
    if output.summary is Some(summary) {
      checks.push({
        ..base,
        summary: Some({ ..summary, values: summary.values.copy(), }),
        atol: Some(summary.atol),
        rtol: Some(summary.rtol),
      })
    } else {
      checks.push({ ..base, metric: output.metric, })
    }
  }
  comparison_from_checks(checks)
}

///|
fn ErrorSummary::validate(self : ErrorSummary) -> Unit raise InputError {
  ignore(Tolerance::new(atol=self.atol, rtol=self.rtol, equal_inf=false))
  if self.error_quantile is Some(q) {
    guard q >= 0 && q <= 1 && self.values.contains("quantile") else {
      raise InvalidInput("invalid saved quantile")
    }
  }
  for stat, (a, r) in self.values {
    guard stat is ("max" | "mean" | "median" | "quantile") && !(a < 0 || r < 0) else {
      raise InvalidInput("invalid saved statistic \{stat}")
    }
  }
  guard self.check_error_stat == "elemwise" ||
    self.values.contains(self.check_error_stat) else {
    raise InvalidInput("missing saved statistic \{self.check_error_stat}")
  }
}

///|
/// Validate one metric-specific threshold without comparing tensors.
pub fn check_metric_bound(
  metric : String,
  threshold : Double,
) -> Unit raise InputError {
  if metric == "lpips" {
    guard threshold.is_finite() && threshold >= 0 else {
      raise InvalidInput("LPIPS threshold must be finite and non-negative")
    }
  } else {
    let (kind, _) = parse_metric(metric)
    kind.check(threshold)
  }
}

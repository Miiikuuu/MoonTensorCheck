// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy AccuracyResults.reevaluate. Preserve the input,
// rebuild verdicts from measurements and reject unavailable statistics.

///|
/// A per-output threshold for one of the supported comparison families.
/// A statistic threshold carries the statistic name, atol and rtol.
pub(all) enum ScoreThreshold {
  MetricLimit(String, Double)
  ErrorLimits(String, Double, Double)
}

///|
/// List each output once, preserving first appearance across pairs and rows.
pub fn SavedAccuracy::output_names(self : SavedAccuracy) -> Array[String] {
  let names = Map([])
  for pair in self.pairs {
    for row in pair.iterations {
      for name, _ in row {
        names[name] = true
      }
    }
  }
  names.keys().to_array()
}

///|
priv struct Recheck {
  threshold : Double?
  threshold_by_name : Map[String, Double]
  stat : String?
  stat_by_name : Map[String, String]
  atol : Double?
  rtol : Double?
  atol_by_name : Map[String, Double]
  rtol_by_name : Map[String, Double]
}

///|
fn Recheck::is_simple(self : Recheck) -> Bool {
  self.stat is Some(_) ||
  !self.stat_by_name.is_empty() ||
  self.atol is Some(_) ||
  self.rtol is Some(_) ||
  !self.atol_by_name.is_empty() ||
  !self.rtol_by_name.is_empty()
}

///|
fn SavedAccuracy::criterion(
  self : SavedAccuracy,
) -> (String?, Map[String, Bool]) raise InputError {
  let mut kind = None
  let names = Map([])
  for pair in self.pairs {
    for row in pair.iterations {
      for name, score in row {
        names[name] = true
        let current = match score {
          Verdict(_) => continue
          Errors(_) => "simple"
          Scalar(metric, _, _) => metric
        }
        guard kind is None || kind == Some(current) else {
          raise InvalidInput("mixed criteria in one saved comparison")
        }
        kind = Some(current)
      }
    }
  }
  (kind, names)
}

///|
fn Recheck::select(
  self : Recheck,
  results : ArrayView[SavedAccuracy],
  metric : String?,
  all_names? : Map[String, Bool],
) -> (SavedAccuracy, Map[String, Bool]) raise InputError {
  let simple = self.is_simple()
  guard !simple ||
    (
      (metric is None || metric is Some("simple")) &&
      self.threshold is None &&
      self.threshold_by_name.is_empty()
    ) else {
    raise InvalidInput("cannot mix metric thresholds and error tolerances")
  }
  let requested = if simple { Some("simple") } else { metric }
  let mut selected = None
  for saved in results {
    saved.validate()
    let (kind, names) = saved.criterion()
    if all_names is Some(known) {
      for name, _ in names {
        known[name] = true
      }
    }
    if requested is None || kind == requested {
      guard selected is None else {
        raise InvalidInput(
          "ambiguous saved comparisons: select one metric or error statistic",
        )
      }
      selected = Some((saved, kind, names))
    }
  }
  guard selected is Some((result, criterion, names)) else {
    raise InvalidInput("no saved comparison matches the requested criterion")
  }
  guard criterion is Some(kind) else {
    raise InvalidInput("no stored scores: compare the original outputs again")
  }
  if kind == "simple" {
    guard self.threshold is None && self.threshold_by_name.is_empty() else {
      raise InvalidInput(
        "a scalar metric threshold requires saved metric scores",
      )
    }
    if self.stat is Some(stat) {
      ignore(Mode::parse(stat, 0.0))
    }
    ignore(
      Tolerance::new(
        atol=self.atol.unwrap_or(0),
        rtol=self.rtol.unwrap_or(0),
        equal_inf=false,
      ),
    )
  } else if self.threshold is Some(limit) {
    check_metric_bound(kind, limit)
  }
  for
    keys in [
      self.threshold_by_name.keys(),
      self.stat_by_name.keys(),
      self.atol_by_name.keys(),
      self.rtol_by_name.keys(),
    ] {
    for name in keys {
      guard names.contains(name) else {
        raise InvalidInput("unknown saved output: \{name}")
      }
    }
  }
  (result, names)
}

///|
fn Recheck::evaluate(
  self : Recheck,
  name : String,
  score : SavedScore,
) -> Check raise InputError {
  let base = named_check(name, true)
  match score {
    Verdict(_) =>
      raise InvalidInput(
        "\{name}: no stored scores for structural or rank comparisons",
      )
    Scalar(metric, value, old) => {
      let threshold = self.threshold_by_name
        .get(name)
        .unwrap_or(self.threshold.unwrap_or(old))
      check_metric_bound(metric, threshold)
      let passed = metric_passed(metric, value, threshold)
      {
        ..base,
        status: verdict(passed),
        metric: Some({ metric, value, threshold, passed, }),
      }
    }
    Errors(s) => {
      let stat = self.stat_by_name
        .get(name)
        .unwrap_or(self.stat.unwrap_or(s.check_error_stat))
      guard stat != "elemwise" else {
        raise InvalidInput(
          "\{name}: elementwise checks need raw outputs; select a saved scalar statistic",
        )
      }
      guard s.values.get(stat) is Some((a, r)) else {
        raise InvalidInput("\{name}: no saved \{stat} statistic")
      }
      let atol = self.atol_by_name
        .get(name)
        .unwrap_or(self.atol.unwrap_or(s.atol))
      let rtol = self.rtol_by_name
        .get(name)
        .unwrap_or(self.rtol.unwrap_or(s.rtol))
      ignore(Tolerance::new(atol~, rtol~, equal_inf=false))
      let passed = a <= atol || r <= rtol
      {
        ..base,
        status: verdict(passed),
        summary: Some({
          ..s,
          values: s.values.copy(),
          check_error_stat: stat,
          atol,
          rtol,
          passed,
        }),
        atol: Some(atol),
        rtol: Some(rtol),
      }
    }
  }
}

///|
/// Rebuild per-sample and aggregate verdicts from one selected criterion.
/// Retain original bounds and aggregation unless explicitly overridden.
/// No raw tensor values or inferred elementwise counts are required.
pub fn reevaluate(
  results : ArrayView[SavedAccuracy],
  metric? : String,
  threshold? : Double,
  threshold_by_name~ : Map[String, Double] = Map([]),
  check_error_stat? : String,
  check_error_stat_by_name~ : Map[String, String] = Map([]),
  atol? : Double,
  rtol? : Double,
  atol_by_name~ : Map[String, Double] = Map([]),
  rtol_by_name~ : Map[String, Double] = Map([]),
  check_average? : Bool,
) -> AccuracyResult raise InputError {
  let settings : Recheck = {
    threshold,
    threshold_by_name,
    stat: check_error_stat,
    stat_by_name: check_error_stat_by_name,
    atol,
    rtol,
    atol_by_name,
    rtol_by_name,
  }
  let (saved, _) = settings.select(results, metric)
  settings.apply(saved, check_average)
}

///|
/// Recheck one saved criterion with a complete map of per-output limits.
/// The threshold family selects a unique criterion. A script may also have
/// seen outputs belonging only to other criteria in the same document.
pub fn reevaluate_with_thresholds(
  results : ArrayView[SavedAccuracy],
  thresholds : Map[String, ScoreThreshold],
  check_average? : Bool,
) -> AccuracyResult raise InputError {
  guard !thresholds.is_empty() else {
    raise InvalidInput("expected per-output thresholds")
  }
  let settings : Recheck = {
    threshold: None,
    threshold_by_name: {},
    stat: None,
    stat_by_name: {},
    atol: None,
    rtol: None,
    atol_by_name: {},
    rtol_by_name: {},
  }
  let mut metric = None
  for name, threshold in thresholds {
    let kind = match threshold {
      MetricLimit(kind, value) => {
        check_metric_bound(kind, value)
        kind
      }
      ErrorLimits(stat, atol, rtol) => {
        guard stat is ("max" | "mean" | "median" | "quantile") else {
          raise InvalidInput("\{name}: expected a scalar error statistic")
        }
        ignore(Tolerance::new(atol~, rtol~, equal_inf=false))
        "simple"
      }
    }
    guard metric is None || metric == Some(kind) else {
      raise InvalidInput("\{name}: mixed threshold families")
    }
    metric = Some(kind)
  }
  let known = Map([])
  let (saved, names) = settings.select(results, metric, all_names=known)
  for name, _ in thresholds {
    guard known.contains(name) else {
      raise InvalidInput("unknown saved output: \{name}")
    }
  }
  for name, _ in names {
    guard thresholds.get(name) is Some(bound) else {
      raise InvalidInput("\{name}: missing threshold")
    }
    match bound {
      MetricLimit(_, value) => settings.threshold_by_name[name] = value
      ErrorLimits(stat, atol, rtol) => {
        settings.stat_by_name[name] = stat
        settings.atol_by_name[name] = atol
        settings.rtol_by_name[name] = rtol
      }
    }
  }
  settings.apply(saved, check_average)
}

///|
fn Recheck::apply(
  settings : Recheck,
  saved : SavedAccuracy,
  check_average : Bool?,
) -> AccuracyResult raise InputError {
  let average = check_average.unwrap_or(saved.aggregation == "average")
  let pairs = saved.pairs.map(pair => {
    let iterations = pair.iterations.mapi((index, row) => {
      let checks = []
      for name, score in row {
        let check = settings.evaluate(name, score) catch {
          InvalidInput(msg) =>
            raise InvalidInput(
              "pair \{pair.reference},\{pair.actual}, iteration \{index}: \{msg}",
            )
        }
        checks.push(check)
      }
      comparison_from_checks(checks)
    })
    summarize_pair(
      pair.reference_index,
      pair.actual_index,
      pair.reference,
      pair.actual,
      iterations,
      average,
    )
  })
  summarize_accuracy(pairs, average, false)
}

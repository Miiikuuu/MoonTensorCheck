// SPDX-License-Identifier: Apache-2.0

///|
const PASS = "pass"

///|
/// Compare by exact name and shape by default. Report reference outputs in
/// order, then any unexpected outputs in the order they were observed.
pub fn compare(
  reference : Tensors,
  actual : Tensors,
  atol~ : Double = 1.0e-5,
  rtol~ : Double = 1.0e-5,
  equal_inf~ : Bool = false,
  matching? : Matching,
) -> Report raise InputError {
  compare_named(reference, actual, atol~, rtol~, equal_inf~, matching?)
}

///|
/// Apply exact-name overrides independently, falling back to each global
/// tolerance. Reject unknown names to catch misspelled configuration.
pub fn compare_named(
  reference : Tensors,
  actual : Tensors,
  atol_by_name~ : Map[String, Double] = Map([]),
  rtol_by_name~ : Map[String, Double] = Map([]),
  atol~ : Double = 1.0e-5,
  rtol~ : Double = 1.0e-5,
  equal_inf~ : Bool = false,
  matching? : Matching,
) -> Report raise InputError {
  compare_stat(
    reference,
    actual,
    check_error_stat="elemwise",
    atol_by_name~,
    rtol_by_name~,
    atol~,
    rtol~,
    equal_inf~,
    matching?,
  )
}

///|
/// Compare using elemwise (default), max, mean, median or quantile.
/// Per-output modes, quantiles and bounds override defaults independently.
/// Named quantiles require an effective quantile mode for that output.
/// collect_stats retains max, mean and median scores for re-evaluation.
/// on_output receives a lazy error view for each successfully aligned
/// tensor, including numerical mismatches. It skips structural failures.
pub fn compare_stat(
  reference : Tensors,
  actual : Tensors,
  check_error_stat~ : String = "elemwise",
  collect_stats~ : Bool = false,
  on_output? : (ErrorView) -> Unit,
  error_quantile? : Double,
  check_error_stat_by_name~ : Map[String, String] = Map([]),
  error_quantile_by_name~ : Map[String, Double] = Map([]),
  atol_by_name~ : Map[String, Double] = Map([]),
  rtol_by_name~ : Map[String, Double] = Map([]),
  atol~ : Double = 1.0e-5,
  rtol~ : Double = 1.0e-5,
  equal_inf~ : Bool = false,
  matching? : Matching,
) -> Report raise InputError {
  let (default_mode, modes) = resolve_modes(
    reference, check_error_stat, error_quantile, check_error_stat_by_name, error_quantile_by_name,
  )
  let global = Tolerance::new(atol~, rtol~, equal_inf~)
  check_overrides(reference, atol_by_name, "atol")
  check_overrides(reference, rtol_by_name, "rtol")
  let comparison = run_comparison(reference, actual, matching, (
    expected,
    t,
    check,
  ) => {
    let name = expected.name
    let mode = modes.get(name).unwrap_or(default_mode)
    let named = atol_by_name.contains(name) || rtol_by_name.contains(name)
    let tolerance = if named {
      Tolerance::new(
        atol=atol_by_name.get(name).unwrap_or(atol),
        rtol=rtol_by_name.get(name).unwrap_or(rtol),
        equal_inf~,
      )
    } else {
      global
    }
    let bounded = if named {
      { ..check, atol: Some(tolerance.atol), rtol: Some(tolerance.rtol), }
    } else {
      check
    }
    guard t is Some(observed) else { return bounded }
    let (stats, summary) = match check.strided_reader(observed) {
      Some(cursor) => measure(expected, cursor, tolerance, mode, collect_stats)
      None => measure(expected, observed, tolerance, mode, collect_stats)
    }
    let passed = match stats.decision {
      None => stats.mismatches == 0
      Some(d) => d.passed
    }
    if on_output is Some(visit) {
      visit(ErrorView::new(expected, observed, check, tolerance, stats, passed))
    }
    { ..bounded, status: verdict(passed), stats: Some(stats), summary, }
  })
  {
    passed: comparison.passed,
    first_failure: comparison.first_failure,
    atol,
    rtol,
    equal_inf,
    checks: comparison.checks,
  }
}

///|
fn verdict(passed : Bool) -> String {
  if passed {
    PASS
  } else {
    "mismatch"
  }
}

///|
/// Apply a comparison strategy to reference outputs in order. A missing or
/// mismatched output has metadata but no usable candidate. This keeps shape
/// checks and the order of unexpected outputs consistent across strategies.
/// A transpose is deferred. Each strategy chooses a sequential cursor or
/// materializes an aligned tensor when it needs random access.
fn run_comparison(
  reference : Tensors,
  actual : Tensors,
  policy : Matching?,
  evaluate : (Tensor, Tensor?, Check) -> Check raise InputError,
) -> Comparison raise InputError {
  guard !reference.is_empty() && !actual.is_empty() else {
    raise InvalidInput("comparison requires nonempty outputs")
  }
  let names = plan_names(reference, actual, policy)
  let relaxed = policy is Some({ check_shapes: false, .. })
  let checks : Array[Check] = Array(capacity=reference.entries.length())
  for name, expected in reference.entries {
    let (observed, strategy) = match names {
      None => (actual.entries.get(name), "exact")
      Some(plan) =>
        match plan.pairs.get(name) {
          Some((key, strategy)) => (actual.entries.get(key), strategy)
          None => (None, "")
        }
    }
    let (candidate, alignment) = match observed {
      None => (None, None)
      Some(t) => align_candidate(expected, t, strategy, relaxed)
    }
    let status = match (observed, candidate) {
      (None, _) => "missing"
      (_, None) => "shape_mismatch"
      _ => PASS
    }
    let check : Check = {
      name,
      status,
      reference: Some(expected.info()),
      actual: observed.map(t => t.info()),
      alignment,
      stats: None,
      summary: None,
      metric: None,
      indices: None,
      atol: None,
      rtol: None,
    }
    checks.push(evaluate(expected, candidate, check))
  }
  for name, t in actual.entries {
    let used = match names {
      Some(plan) => plan.used.contains(name)
      None => reference.entries.contains(name)
    }
    if !used {
      checks.push({
        name,
        status: "unexpected",
        reference: None,
        actual: Some(t.info()),
        alignment: None,
        stats: None,
        summary: None,
        metric: None,
        indices: None,
        atol: None,
        rtol: None,
      })
    }
  }
  comparison_from_checks(checks)
}

///|
fn named_check(name : String, passed : Bool) -> Check {
  {
    name,
    status: verdict(passed),
    reference: None,
    actual: None,
    alignment: None,
    stats: None,
    summary: None,
    metric: None,
    indices: None,
    atol: None,
    rtol: None,
  }
}

///|
/// Build a comparison from ordered, named decisions. A decision can refer
/// to multiple outputs, so it carries no tensor metadata or numeric score.
pub fn from_verdicts(
  verdicts : Map[String, Bool],
) -> Comparison raise InputError {
  guard !verdicts.is_empty() else {
    raise InvalidInput("expected at least one comparison verdict")
  }
  let checks = []
  for name, passed in verdicts {
    guard !name.is_blank() else {
      raise InvalidInput("comparison verdict names must be nonblank")
    }
    checks.push(named_check(name, passed))
  }
  comparison_from_checks(checks)
}

///|
fn comparison_from_checks(checks : Array[Check]) -> Comparison {
  let first_failure = for c in checks {
    if c.status != PASS {
      break Some(c.name)
    }
  } nobreak {
    None
  }
  {
    passed: first_failure is None,
    first_failure,
    checks,
    atol: None,
    rtol: None,
    equal_inf: None,
  }
}

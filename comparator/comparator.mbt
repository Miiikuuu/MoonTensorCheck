// SPDX-License-Identifier: Apache-2.0

///|
const PASS = "pass"

///|
/// Compare by exact name, reporting all reference outputs in their original
/// order, then any unexpected outputs in the order they were observed.
pub fn compare(
  reference : Tensors,
  actual : Tensors,
  atol~ : Double = 1.0e-5,
  rtol~ : Double = 1.0e-5,
  equal_inf~ : Bool = false,
) -> Report raise InputError {
  compare_named(reference, actual, atol~, rtol~, equal_inf~)
}

///|
fn check_overrides(
  reference : Tensors,
  overrides : Map[String, Double],
  field : String,
) -> Unit raise InputError {
  for name, value in overrides {
    guard reference.entries.contains(name) else {
      raise InvalidInput("\{field}: unknown reference tensor \{name}")
    }
    guard value.is_finite() && value >= 0 else {
      raise InvalidInput("\{field} for \{name} must be finite and non-negative")
    }
  }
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
  )
}

///|
/// Compare using elemwise, max, mean, median or quantile. Quantile uses
/// linear interpolation and defaults to 0.99. Named bounds take priority.
pub fn compare_stat(
  reference : Tensors,
  actual : Tensors,
  check_error_stat~ : String,
  error_quantile? : Double,
  atol_by_name~ : Map[String, Double] = Map([]),
  rtol_by_name~ : Map[String, Double] = Map([]),
  atol~ : Double = 1.0e-5,
  rtol~ : Double = 1.0e-5,
  equal_inf~ : Bool = false,
) -> Report raise InputError {
  let mode = Mode::parse(check_error_stat, error_quantile)
  let global = Tolerance::new(atol~, rtol~, equal_inf~)
  check_overrides(reference, atol_by_name, "atol")
  check_overrides(reference, rtol_by_name, "rtol")
  let checks : Array[Check] = Array(capacity=reference.entries.length())
  for name, expected in reference.entries {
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
    checks.push(
      check_output(expected, actual.entries.get(name), tolerance, mode, named~),
    )
  }
  for name, t in actual.entries {
    if !reference.entries.contains(name) {
      checks.push({
        name,
        status: "unexpected",
        reference: None,
        actual: Some(t.info()),
        stats: None,
        atol: None,
        rtol: None,
      })
    }
  }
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
    atol,
    rtol,
    equal_inf,
    checks,
  }
}

///|
/// Only a matched pair with identical dimensions can reach the numeric loop.
fn check_output(
  expected : Tensor,
  observed : Tensor?,
  tolerance : Tolerance,
  mode : Mode,
  named~ : Bool,
) -> Check {
  let (status, stats) = match observed {
    None => ("missing", None)
    Some(t) if t.shape != expected.shape => ("shape_mismatch", None)
    Some(t) => {
      let stats = measure(expected, t, tolerance, mode)
      let passed = match stats.decision {
        None => stats.mismatches == 0
        Some(d) => d.passed
      }
      let status = if passed { PASS } else { "mismatch" }
      (status, Some(stats))
    }
  }
  {
    name: expected.name,
    status,
    reference: Some(expected.info()),
    actual: observed.map(t => t.info()),
    stats,
    atol: if named {
      Some(tolerance.atol)
    } else {
      None
    },
    rtol: if named {
      Some(tolerance.rtol)
    } else {
      None
    },
  }
}

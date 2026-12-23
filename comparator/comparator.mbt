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
/// Compare using elemwise (default), max, mean, median or quantile.
/// Per-output modes, quantiles and bounds override defaults independently.
/// Named quantiles require an effective quantile mode for that output.
pub fn compare_stat(
  reference : Tensors,
  actual : Tensors,
  check_error_stat~ : String = "elemwise",
  error_quantile? : Double,
  check_error_stat_by_name~ : Map[String, String] = Map([]),
  error_quantile_by_name~ : Map[String, Double] = Map([]),
  atol_by_name~ : Map[String, Double] = Map([]),
  rtol_by_name~ : Map[String, Double] = Map([]),
  atol~ : Double = 1.0e-5,
  rtol~ : Double = 1.0e-5,
  equal_inf~ : Bool = false,
) -> Report raise InputError {
  let (default_mode, modes) = resolve_modes(
    reference, check_error_stat, error_quantile, check_error_stat_by_name, error_quantile_by_name,
  )
  let global = Tolerance::new(atol~, rtol~, equal_inf~)
  check_overrides(reference, atol_by_name, "atol")
  check_overrides(reference, rtol_by_name, "rtol")
  let checks : Array[Check] = Array(capacity=reference.entries.length())
  for name, expected in reference.entries {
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

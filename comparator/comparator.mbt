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
  let tolerance = Tolerance::new(atol~, rtol~, equal_inf~)
  let checks : Array[Check] = Array(capacity=reference.entries.length())
  for name, expected in reference.entries {
    checks.push(check_output(expected, actual.entries.get(name), tolerance))
  }
  for name, t in actual.entries {
    if !reference.entries.contains(name) {
      checks.push({
        name,
        status: "unexpected",
        reference: None,
        actual: Some(t.info()),
        stats: None,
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
) -> Check {
  let (status, stats) = match observed {
    None => ("missing", None)
    Some(t) if t.shape != expected.shape => ("shape_mismatch", None)
    Some(t) => {
      let stats = measure(expected, t, tolerance)
      let status = if stats.mismatches == 0 { PASS } else { "mismatch" }
      (status, Some(stats))
    }
  }
  {
    name: expected.name,
    status,
    reference: Some(expected.info()),
    actual: observed.map(t => t.info()),
    stats,
  }
}

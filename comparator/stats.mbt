// SPDX-License-Identifier: Apache-2.0

///|
fn coordinates(flat : Int32, shape : ReadOnlyArray[Int32]) -> Array[Int32] {
  let index = Array::make(shape.length(), 0)
  let mut n = flat
  for i = shape.length() - 1; i >= 0; i = i - 1 {
    index[i] = n % shape[i]
    n = n / shape[i]
  }
  index
}

///|
const SAMPLE_LIMIT = 10

///|
/// Both tensors have already been validated and have equal shapes. Keep
/// running totals even after the sample limit has been reached.
fn measure(
  reference : Tensor,
  actual : Tensor,
  tolerance : Tolerance,
  mode : Mode,
) -> Stats {
  let count = reference.data.length()
  let mut mismatches = 0
  let mut nan_pairs = 0
  let mut inf_pairs = 0
  // Errors are nonnegative. The sentinel survives empty and all-NaN inputs.
  let mut max_abs = -1.0
  let mut max_rel = -1.0
  let mut worst = -1
  let samples = []
  let reducers = if mode is Elemwise {
    None
  } else {
    Some((Reducer::new(mode, count), Reducer::new(mode, count)))
  }
  for i, expected in reference.data {
    let observed = actual.data[i]
    if expected.is_nan() || observed.is_nan() {
      nan_pairs += 1
    }
    if expected.is_inf() || observed.is_inf() {
      inf_pairs += 1
    }
    let diff = tolerance.evaluate(expected, observed)
    if reducers is Some((absolute, relative)) {
      absolute.push(mode, diff.absolute)
      relative.push(mode, diff.relative)
    }
    if diff.absolute > max_abs {
      max_abs = diff.absolute
      worst = i
    }
    if diff.relative > max_rel {
      max_rel = diff.relative
    }
    if !diff.passed {
      mismatches += 1
      if samples.length() < SAMPLE_LIMIT {
        samples.push(Sample::{
          index: coordinates(i, reference.shape),
          reference: expected,
          actual: observed,
          abs_diff: diff.absolute,
          rel_diff: diff.relative,
        })
      }
    }
  }
  {
    count,
    mismatches,
    mismatch_ratio: if count == 0 {
      0.0
    } else {
      mismatches.to_double() / count.to_double()
    },
    nan_pairs,
    inf_pairs,
    max_abs_diff: if max_abs < 0 {
      None
    } else {
      Some(max_abs)
    },
    max_rel_diff: if max_rel < 0 {
      None
    } else {
      Some(max_rel)
    },
    max_abs_index: if worst < 0 {
      None
    } else {
      Some(coordinates(worst, reference.shape))
    },
    samples,
    decision: match reducers {
      None => None
      Some((a, b)) => mode.decide(a, b, count, tolerance)
    },
  }
}

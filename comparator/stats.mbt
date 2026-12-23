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
  collect_stats : Bool,
) -> (Stats, ErrorSummary?) {
  let count = reference.data.length()
  let mut mismatches = 0
  let mut nan_pairs = 0
  let mut inf_pairs = 0
  // Errors are nonnegative. The sentinel survives empty and all-NaN inputs.
  let mut max_abs = -1.0
  let mut max_rel = -1.0
  let mut nan_abs = false
  let mut nan_rel = false
  let mut worst = -1
  let samples = []
  let mean = !collect_stats && mode is Mean
  let reducers = if collect_stats {
    Some((Reducer::new(Median, count), Reducer::new(Median, count)))
  } else if mode is (Elemwise | Maximum) {
    None
  } else {
    Some((Reducer::new(mode, count), Reducer::new(mode, count)))
  }
  for i, expected in reference.data {
    let observed = actual.data[i]
    let diff = tolerance.evaluate(expected, observed)
    if expected.is_nan() || observed.is_nan() {
      nan_pairs += 1
      nan_abs = true
      nan_rel = true
    }
    if expected.is_inf() || observed.is_inf() {
      inf_pairs += 1
      // Finite pairs cannot produce NaN with the zero-denominator rule.
      // Infinity can produce NaN in just the relative error (Inf / Inf).
      nan_abs = nan_abs || diff.absolute.is_nan()
      nan_rel = nan_rel || diff.relative.is_nan()
    }
    if reducers is Some((absolute, relative)) {
      absolute.push(mean, diff.absolute)
      relative.push(mean, diff.relative)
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
  let maximum = (
    decision_maximum(max_abs, nan_abs),
    decision_maximum(max_rel, nan_rel),
  )
  let (decision, summary) = if collect_stats && reducers is Some((a, r)) {
    // Compute the mean before selection reorders the sample buffers.
    let values = Map([])
    values["max"] = maximum
    values["mean"] = (a.finish(Mean, count), r.finish(Mean, count))
    values["median"] = (a.finish(Median, count), r.finish(Median, count))
    let stat = match mode {
      Maximum => "max"
      Mean => "mean"
      Median => "median"
      Quantile(_) => {
        values["quantile"] = (a.finish(mode, count), r.finish(mode, count))
        "quantile"
      }
      Elemwise => "elemwise"
    }
    let decision = match values.get(stat) {
      None => None
      Some((a, r)) => mode.decide(a, r, tolerance)
    }
    let summary : ErrorSummary = {
      values,
      error_quantile: if mode is Quantile(q) {
        Some(q)
      } else {
        None
      },
      check_error_stat: stat,
      atol: tolerance.atol,
      rtol: tolerance.rtol,
      passed: if decision is Some(d) {
        d.passed
      } else {
        mismatches == 0
      },
    }
    (decision, Some(summary))
  } else {
    let decision = match reducers {
      None => mode.decide(maximum.0, maximum.1, tolerance)
      Some((a, b)) =>
        mode.decide(a.finish(mode, count), b.finish(mode, count), tolerance)
    }
    (decision, None)
  }
  let stats : Stats = {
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
    decision,
  }
  (stats, summary)
}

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
// Specialize the diagnostic pass. Plain elementwise comparisons and
// maxima never touch the reduction buffers or update histogram counters.
priv trait ErrorSink {
  fn record(Self, Difference) -> Unit
}

///|
#inline
impl ErrorSink for Unit with fn record(_, _) {
  ()
}

///|
priv struct ErrorBuffers {
  absolute : Reducer
  relative : Reducer
  mean : Bool
}

///|
fn ErrorBuffers::new(mode : Mode, count : Int32) -> ErrorBuffers {
  {
    absolute: Reducer::new(mode, count),
    relative: Reducer::new(mode, count),
    mean: mode is Mean,
  }
}

///|
#inline
impl ErrorSink for ErrorBuffers with fn record(self, diff) {
  self.absolute.push(self.mean, diff.absolute)
  self.relative.push(self.mean, diff.relative)
}

///|
priv struct SavedBins {
  bins : BinCounts
  means : ErrorBuffers
}

///|
#inline
impl ErrorSink for SavedBins with fn record(self, diff) {
  ErrorSink::record(self.bins, diff)
  ErrorSink::record(self.means, diff)
}

///|
fn[R : SampleSource, S : ErrorSink] scan_errors(
  reference : Tensor,
  actual : R,
  tolerance : Tolerance,
  sink : S,
) -> (Stats, (Double, Double)) {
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
  for i, expected in reference.data {
    let observed = actual.read_next(i)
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
    sink.record(diff)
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
    decision: None,
  }
  (stats, maximum)
}

///|
/// Both inputs have the same number of values in reference order. Keep
/// running totals even after the sample limit has been reached.
fn[R : SampleSource] measure(
  reference : Tensor,
  actual : R,
  tolerance : Tolerance,
  mode : Mode,
  collect_stats : Bool,
) -> (Stats, ErrorSummary?) {
  let count = reference.data.length()
  let large = count > ORDER_LIMIT &&
    (collect_stats || mode is (Median | Quantile(_)))
  let bins = if large { Some(BinCounts::new()) } else { None }
  let reducers = if collect_stats {
    Some(ErrorBuffers::new(if large { Mean } else { Median }, count))
  } else if large || mode is (Elemwise | Maximum) {
    None
  } else {
    Some(ErrorBuffers::new(mode, count))
  }
  let (stats, maximum) = match (bins, reducers) {
    (None, None) => scan_errors(reference, actual, tolerance, ())
    (None, Some(buffers)) => scan_errors(reference, actual, tolerance, buffers)
    (Some(counts), None) => scan_errors(reference, actual, tolerance, counts)
    (Some(counts), Some(means)) =>
      scan_errors(reference, actual, tolerance, SavedBins::{
        bins: counts,
        means,
      })
  }
  let (decision, summary) = if collect_stats &&
    reducers is Some({ absolute: a, relative: r, .. }) {
    // Compute the mean before selection reorders the sample buffers.
    let values = Map([])
    values["max"] = maximum
    values["mean"] = (a.finish(Mean, count), r.finish(Mean, count))
    values["median"] = match bins {
      None => (a.finish(Median, count), r.finish(Median, count))
      Some(counts) =>
        bounded_order(reference, actual, tolerance, Median, maximum, counts)
    }
    let stat = match mode {
      Maximum => "max"
      Mean => "mean"
      Median => "median"
      Quantile(_) => {
        values["quantile"] = match bins {
          None => (a.finish(mode, count), r.finish(mode, count))
          Some(counts) =>
            bounded_order(reference, actual, tolerance, mode, maximum, counts)
        }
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
        stats.mismatches == 0
      },
    }
    (decision, Some(summary))
  } else if bins is Some(counts) {
    let (a, b) = bounded_order(
      reference, actual, tolerance, mode, maximum, counts,
    )
    (mode.decide(a, b, tolerance), None)
  } else {
    let decision = match reducers {
      None => mode.decide(maximum.0, maximum.1, tolerance)
      Some({ absolute: a, relative: b, .. }) =>
        mode.decide(a.finish(mode, count), b.finish(mode, count), tolerance)
    }
    (decision, None)
  }
  ({ ..stats, decision, }, summary)
}

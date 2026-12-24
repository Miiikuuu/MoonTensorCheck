// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from NVIDIA Polygraphy, polygraphy/comparator/compare.py.
// MoonTensorCheck uses float64 products with bounded pairwise summation.
// The first argument supplies the reference peak and signal power.

///|
/// L2 and LPIPS values use maxima. Other scalar metrics use minima.
/// PSNR and SNR values and their thresholds are expressed in decibels.
#derive(ToJson, FromJson)
pub struct MetricDecision {
  metric : String
  threshold : Double
  value : Double
  passed : Bool
}

///|
priv enum Metric {
  L2
  Cosine
  Psnr
  Snr
}

///|
fn Metric::check(self : Metric, x : Double) -> Unit raise InputError {
  guard x.is_finite() else { raise InvalidInput("threshold must be finite") }
  match self {
    L2 if x < 0 => raise InvalidInput("L2 threshold must be non-negative")
    Cosine if x < -1.0 || x > 1.0 =>
      raise InvalidInput("cosine threshold must be in [-1, 1]")
    _ => ()
  }
}

///|
fn parse_metric(metric : String) -> (Metric, Double) raise InputError {
  match metric {
    "l2" => (L2, 1.0e-5)
    "cosine" => (Cosine, 0.997)
    "psnr" => (Psnr, 30.0)
    "snr" => (Snr, 20.0)
    _ => raise InvalidInput("unknown metric: \{metric}")
  }
}

///|
/// Compare each tensor with one metric. Use an inclusive maximum for l2
/// (1e-5) and inclusive minima for cosine (0.997), psnr (30) and snr (20).
/// Thresholds are finite and may be overridden by exact reference name.
pub fn compare_metric(
  reference : Tensors,
  actual : Tensors,
  metric~ : String,
  threshold? : Double,
  threshold_by_name~ : Map[String, Double] = Map([]),
  matching? : Matching,
) -> Comparison raise InputError {
  let (kind, fallback) = parse_metric(metric)
  compare_scores(
    reference,
    actual,
    metric,
    threshold.unwrap_or(fallback),
    threshold_by_name,
    matching,
    (a, b, check) => {
      match check.strided_reader(b) {
        Some(cursor) => kind.score(a.data, cursor)
        None => kind.score(a.data, b)
      }
    },
  )
}

///|
/// Compare image outputs with a caller-provided LPIPS scorer. Match names
/// and shapes before scoring. A missing or invalid score cannot pass.
pub fn compare_lpips(
  reference : Tensors,
  actual : Tensors,
  score~ : (Tensor, Tensor) -> Double raise InputError,
  threshold~ : Double = 0.1,
  threshold_by_name~ : Map[String, Double] = Map([]),
  matching? : Matching,
) -> Comparison raise InputError {
  compare_scores(
    reference,
    actual,
    "lpips",
    threshold,
    threshold_by_name,
    matching,
    (a, b, check) => {
      let value = score(a, check.materialize(b))
      guard value.is_finite() && value >= 0 else {
        raise InvalidInput(
          "\{a.name}: expected a finite, non-negative LPIPS score",
        )
      }
      value
    },
  )
}

///|
fn compare_scores(
  reference : Tensors,
  actual : Tensors,
  metric : String,
  base : Double,
  threshold_by_name : Map[String, Double],
  matching : Matching?,
  score : (Tensor, Tensor, Check) -> Double raise InputError,
) -> Comparison raise InputError {
  check_metric_bound(metric, base)
  for name, x in threshold_by_name {
    reference.require_name(name, "threshold")
    check_metric_bound(metric, x) catch {
      InvalidInput(msg) => raise InvalidInput("\{name}: \{msg}")
    }
  }
  run_comparison(reference, actual, matching, (expected, observed, check) => {
    guard observed is Some(t) else { return check }
    let threshold = threshold_by_name.get(expected.name).unwrap_or(base)
    let value = score(expected, t, check)
    let passed = metric_passed(metric, value, threshold)
    {
      ..check,
      status: verdict(passed),
      metric: Some({ metric, threshold, value, passed, }),
    }
  })
}

///|
fn metric_passed(metric : String, value : Double, threshold : Double) -> Bool {
  if metric == "l2" || metric == "lpips" {
    value <= threshold
  } else {
    value >= threshold
  }
}

///|
fn[R : SampleSource] Metric::score(
  self : Metric,
  a : ReadOnlyArray[Double],
  b : R,
) -> Double {
  if self is Cosine {
    let sums : CosineProducts = products(a, b)
    let x = sums.square_a.sqrt()
    let y = sums.square_b.sqrt()
    if x == 0.0 && y == 0.0 {
      return 1.0
    }
    if x == 0.0 || y == 0.0 {
      return 0.0
    }
    let c = sums.dot / (x * y)
    return if c > 1.0 { 1.0 } else if c < -1.0 { -1.0 } else { c }
  }
  let (residual, signal_or_peak) = if self is Psnr {
    let sums : PeakNoise = products(a, b)
    (sums.noise, sums.peak)
  } else if self is Snr {
    let sums : Powers = products(a, b)
    (sums.noise, sums.signal)
  } else {
    let noise : Double = products(a, b)
    (noise, 0.0)
  }
  if self is L2 {
    return residual.sqrt()
  }
  if a.is_empty() {
    return @double.not_a_number
  }
  let n = a.length().to_double()
  let mse = residual / n
  if mse == 0.0 {
    return @double.infinity
  }
  if self is Psnr {
    let peak = if signal_or_peak <= 0.0 { 1.0 } else { signal_or_peak }
    return 20.0 * @math.log10(peak) - 10.0 * @math.log10(mse)
  }
  let signal = signal_or_peak / n
  if signal == 0.0 {
    return -@double.infinity
  }
  10.0 * @math.log10(signal / mse)
}

///|
/// Specialize the reduction at compile time. All the sums required by one
/// metric share the same input pass and floating-point addition order.
priv trait Product: Add {
  fn term(Double, Double) -> Self
}

///|
impl Product for Double with fn term(a, b) {
  let d = a - b
  d * d
}

///|
#valtype
priv struct PeakNoise {
  noise : Double
  peak : Double
}

///|
impl Product for PeakNoise with fn term(a, b) {
  let d = a - b
  { noise: d * d, peak: a, }
}

///|
impl Add for PeakNoise with fn add(x, y) {
  {
    noise: x.noise + y.noise,
    peak: if x.peak > y.peak {
      x.peak
    } else {
      y.peak
    },
  }
}

///|
#valtype
priv struct Powers {
  noise : Double
  signal : Double
}

///|
impl Product for Powers with fn term(a, b) {
  let d = a - b
  { noise: d * d, signal: a * a, }
}

///|
impl Add for Powers with fn add(x, y) {
  { noise: x.noise + y.noise, signal: x.signal + y.signal, }
}

///|
#valtype
priv struct CosineProducts {
  square_a : Double
  square_b : Double
  dot : Double
}

///|
impl Product for CosineProducts with fn term(a, b) {
  { square_a: a * a, square_b: b * b, dot: a * b, }
}

///|
impl Add for CosineProducts with fn add(x, y) {
  {
    square_a: x.square_a + y.square_a,
    square_b: x.square_b + y.square_b,
    dot: x.dot + y.dot,
  }
}

///|
/// Accumulate products directly, avoiding full-sized intermediate arrays.
/// NumPy groups contiguous reductions in chunks with eight lanes per leaf.
fn[T : Product, R : SampleSource] products(
  a : ReadOnlyArray[Double],
  b : R,
) -> T {
  let mut total = T::term(0.0, 0.0)
  for start = 0; start < a.length(); {
    let remaining = a.length() - start
    let n = if remaining < MEAN_CHUNK { remaining } else { MEAN_CHUNK }
    total += product_sum(a, b, start, n)
    continue start + n
  }
  total
}

///|
fn[T : Product, R : SampleSource] product_sum(
  a : ReadOnlyArray[Double],
  b : R,
  start : Int32,
  n : Int32,
) -> T {
  if n > 128 {
    let half = n / 16 * 8
    // A strided sample source advances in reference order.
    let left : T = product_sum(a, b, start, half)
    return left + product_sum(a, b, start + half, n - half)
  }
  let end = start + n / 8 * 8
  let mut s0 = T::term(0.0, 0.0)
  let mut s1 = T::term(0.0, 0.0)
  let mut s2 = T::term(0.0, 0.0)
  let mut s3 = T::term(0.0, 0.0)
  let mut s4 = T::term(0.0, 0.0)
  let mut s5 = T::term(0.0, 0.0)
  let mut s6 = T::term(0.0, 0.0)
  let mut s7 = T::term(0.0, 0.0)
  for i = start; i < end; i = i + 8 {
    s0 += T::term(a[i], b.read_next(i))
    s1 += T::term(a[i + 1], b.read_next(i + 1))
    s2 += T::term(a[i + 2], b.read_next(i + 2))
    s3 += T::term(a[i + 3], b.read_next(i + 3))
    s4 += T::term(a[i + 4], b.read_next(i + 4))
    s5 += T::term(a[i + 5], b.read_next(i + 5))
    s6 += T::term(a[i + 6], b.read_next(i + 6))
    s7 += T::term(a[i + 7], b.read_next(i + 7))
  }
  let mut total = s0 + s1 + (s2 + s3) + (s4 + s5 + (s6 + s7))
  for i = end; i < start + n; i = i + 1 {
    total += T::term(a[i], b.read_next(i))
  }
  total
}

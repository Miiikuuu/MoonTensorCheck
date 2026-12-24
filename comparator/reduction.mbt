// SPDX-License-Identifier: Apache-2.0

///|
/// Scalar decision used instead of the elementwise verdict. The separate
/// mismatch count and samples always describe individual pairs.
#derive(ToJson, FromJson)
pub struct Decision {
  check_error_stat : String
  error_quantile : Double?
  abs_diff : Double
  rel_diff : Double
  passed : Bool
}

///|
priv enum Mode {
  Elemwise
  Maximum
  Mean
  Median
  Quantile(Double)
}

///|
fn Mode::parse(name : String, q : Double) -> Mode raise InputError {
  match name {
    "elemwise" => Elemwise
    "max" => Maximum
    "mean" => Mean
    "median" => Median
    "quantile" => Quantile(q)
    _ => raise InvalidInput("unknown check_error_stat: \{name}")
  }
}

///|
/// One reducer per error channel. Small ordered samples fit in memory.
/// Float32 means use bounded chunks like NumPy's buffered cast.
priv struct Reducer {
  mut has_nan : Bool
  mut sum : Float
  values : Array[Double]
}

///|
fn Reducer::new(mode : Mode, count : Int32) -> Reducer {
  let capacity = match mode {
    Median | Quantile(_) => count
    Mean => if count < MEAN_CHUNK { count } else { MEAN_CHUNK }
    Maximum | Elemwise => 0
  }
  { has_nan: false, sum: 0.0, values: Array(capacity~), }
}

///|
const MEAN_CHUNK = 8192

///|
#inline
fn Reducer::push(self : Reducer, mean : Bool, x : Double) -> Unit {
  if self.has_nan {
    return
  }
  if x.is_nan() {
    self.has_nan = true
    return
  }
  self.values.push(x)
  if mean && self.values.length() == MEAN_CHUNK {
    self.sum += sum32(self.values[:])
    self.values.clear()
  }
}

///|
/// Match the reduction order of NumPy's contiguous float32 sum. Group
/// eight lanes per leaf, then combine halves on an eight-element boundary.
/// Keep the lanes local to avoid allocating an array at every leaf.
fn sum32(xs : ArrayView[Double]) -> Float {
  let n = xs.length()
  if n > 128 {
    let half = n / 16 * 8
    return sum32(xs[:half]) + sum32(xs[half:])
  }
  let mut sum : Float = 0.0
  let end = n / 8 * 8
  if end > 0 {
    let mut lane0 = Float::from_double(xs[0])
    let mut lane1 = Float::from_double(xs[1])
    let mut lane2 = Float::from_double(xs[2])
    let mut lane3 = Float::from_double(xs[3])
    let mut lane4 = Float::from_double(xs[4])
    let mut lane5 = Float::from_double(xs[5])
    let mut lane6 = Float::from_double(xs[6])
    let mut lane7 = Float::from_double(xs[7])
    for i = 8; i < end; i = i + 8 {
      lane0 += Float::from_double(xs[i])
      lane1 += Float::from_double(xs[i + 1])
      lane2 += Float::from_double(xs[i + 2])
      lane3 += Float::from_double(xs[i + 3])
      lane4 += Float::from_double(xs[i + 4])
      lane5 += Float::from_double(xs[i + 5])
      lane6 += Float::from_double(xs[i + 6])
      lane7 += Float::from_double(xs[i + 7])
    }
    let left = lane0 + lane1 + (lane2 + lane3)
    let right = lane4 + lane5 + (lane6 + lane7)
    sum = left + right
  }
  for i = end; i < n; i = i + 1 {
    sum += Float::from_double(xs[i])
  }
  sum
}

///|
// A median uses one rank for odd counts, the mean of two ranks otherwise.
// Linear quantiles need the upper neighbor even for integral positions.
fn Mode::ranks(self : Mode, count : Int32) -> (Int32, Bool) {
  match self {
    Median => ((count - 1) / 2, count % 2 == 0)
    Quantile(q) => {
      let rank = ((count - 1).to_double() * q).to_int()
      (rank, rank < count - 1)
    }
    _ => abort("unordered mode")
  }
}

///|
fn Mode::interpolate(
  self : Mode,
  count : Int32,
  a : Double,
  b : Double,
) -> Double {
  match self {
    Median => if count % 2 == 1 { a } else { (a + b) / 2.0 }
    Quantile(q) => {
      let position = (count - 1).to_double() * q
      let t = position - position.to_int().to_double()
      // NumPy interpolates from the nearer endpoint. Preserve IEEE
      // operations even for t=0, where infinity times zero produces NaN.
      if t < 0.5 {
        a + (b - a) * t
      } else {
        b - (b - a) * (1.0 - t)
      }
    }
    _ => abort("unordered mode")
  }
}

///|
fn Reducer::finish(self : Reducer, mode : Mode, count : Int32) -> Double {
  if self.has_nan {
    return @double.not_a_number
  }
  let xs = self.values
  match mode {
    Mean => {
      if count == 0 {
        return @double.not_a_number
      }
      // When retaining values for both mean and median, use the same
      // chunk boundaries as the bounded-memory mean reducer.
      let mut total = self.sum
      let mut start = 0
      while start < xs.length() {
        let end = start + (xs.length() - start).min(MEAN_CHUNK)
        total += sum32(xs[start:end])
        start = end
      }
      Float::from_double(total.to_double() / count.to_double()).to_double()
    }
    Median | Quantile(_) => {
      if count == 0 {
        return if mode is Median { 0.0 } else { @double.infinity }
      }
      let (rank, adjacent) = mode.ranks(count)
      if adjacent {
        let (a, b) = adjacent_ranks(xs, rank)
        mode.interpolate(count, a, b)
      } else {
        let value = select_rank(xs, rank)
        mode.interpolate(count, value, value)
      }
    }
    Elemwise | Maximum => abort("unbuffered mode")
  }
}

///|
/// Diagnostic maxima omit NaN and use a negative sentinel for empty
/// tensors. Scalar maxima propagate NaN and use zero on an empty input.
fn decision_maximum(value : Double, has_nan : Bool) -> Double {
  if has_nan {
    @double.not_a_number
  } else if value < 0 {
    0.0
  } else {
    value
  }
}

///|
fn Mode::decide(
  self : Mode,
  abs_diff : Double,
  rel_diff : Double,
  tolerance : Tolerance,
) -> Decision? {
  let (check_error_stat, error_quantile) = match self {
    Elemwise => return None
    Maximum => ("max", None)
    Mean => ("mean", None)
    Median => ("median", None)
    Quantile(q) => ("quantile", Some(q))
  }
  Some({
    check_error_stat,
    error_quantile,
    abs_diff,
    rel_diff,
    passed: abs_diff <= tolerance.atol || rel_diff <= tolerance.rtol,
  })
}

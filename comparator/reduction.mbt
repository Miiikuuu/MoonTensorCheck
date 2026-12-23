// SPDX-License-Identifier: Apache-2.0

///|
/// Scalar decision used instead of the elementwise verdict. The separate
/// mismatch count and samples always describe individual pairs.
#derive(ToJson)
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
fn Mode::parse(name : String, q : Double?) -> Mode raise InputError {
  guard name == "quantile" || q is None else {
    raise InvalidInput("error_quantile requires check_error_stat=quantile")
  }
  match name {
    "elemwise" => Elemwise
    "max" => Maximum
    "mean" => Mean
    "median" => Median
    "quantile" => {
      let value = q.unwrap_or(0.99)
      guard value >= 0 && value <= 1 else {
        raise InvalidInput("error_quantile must be in [0, 1]")
      }
      Quantile(value)
    }
    _ => raise InvalidInput("unknown check_error_stat: \{name}")
  }
}

///|
/// One reducer per error channel. Only ordered statistics retain the full
/// tensor. Float32 means use bounded chunks like NumPy's buffered cast.
priv struct Reducer {
  mut has_nan : Bool
  mut maximum : Double
  mut sum : Float
  values : Array[Double]
}

///|
fn Reducer::new() -> Reducer {
  { has_nan: false, maximum: 0.0, sum: 0.0, values: [], }
}

///|
const MEAN_CHUNK = 8192

///|
fn Reducer::push(self : Reducer, mode : Mode, x : Double) -> Unit {
  if self.has_nan {
    return
  }
  if x.is_nan() {
    self.has_nan = true
    return
  }
  match mode {
    Maximum => if x > self.maximum { self.maximum = x }
    Mean => {
      self.values.push(x)
      if self.values.length() == MEAN_CHUNK {
        self.sum += sum32(self.values[:])
        self.values.clear()
      }
    }
    Median | Quantile(_) => self.values.push(x)
    Elemwise => ()
  }
}

///|
/// Match the reduction order of NumPy's contiguous float32 sum. Group
/// eight lanes per leaf, then combine halves on an eight-element boundary.
fn sum32(xs : ArrayView[Double]) -> Float {
  let n = xs.length()
  if n > 128 {
    let half = n / 16 * 8
    return sum32(xs[:half]) + sum32(xs[half:])
  }
  let mut sum : Float = 0.0
  let end = n / 8 * 8
  if end > 0 {
    let lanes = FixedArray::makei(8, i => Float::from_double(xs[i]))
    for i = 8; i < end; i = i + 1 {
      lanes[i % 8] += Float::from_double(xs[i])
    }
    let left = lanes[0] + lanes[1] + (lanes[2] + lanes[3])
    let right = lanes[4] + lanes[5] + (lanes[6] + lanes[7])
    sum = left + right
  }
  for i = end; i < n; i = i + 1 {
    sum += Float::from_double(xs[i])
  }
  sum
}

///|
fn Reducer::finish(self : Reducer, mode : Mode, count : Int32) -> Double {
  if self.has_nan {
    return @double.not_a_number
  }
  let xs = self.values
  match mode {
    Maximum => self.maximum
    Mean => {
      if count == 0 {
        return @double.not_a_number
      }
      let total = self.sum + sum32(xs[:])
      Float::from_double(total.to_double() / count.to_double()).to_double()
    }
    Median => {
      if count == 0 {
        return 0.0
      }
      xs.sort()
      let mid = count / 2
      if count % 2 == 1 {
        xs[mid]
      } else {
        (xs[mid - 1] + xs[mid]) / 2.0
      }
    }
    Quantile(q) => {
      if count == 0 {
        return @double.infinity
      }
      xs.sort()
      let position = (count - 1).to_double() * q
      let lo = position.to_int()
      let a = xs[lo]
      let b = if lo == count - 1 { a } else { xs[lo + 1] }
      let t = position - lo.to_double()
      // NumPy interpolates from the nearer endpoint. Preserve IEEE
      // operations even for t=0, where infinity times zero produces NaN.
      if t < 0.5 {
        a + (b - a) * t
      } else {
        b - (b - a) * (1.0 - t)
      }
    }
    Elemwise => abort("elementwise mode has no scalar reduction")
  }
}

///|
fn Mode::decide(
  self : Mode,
  absolute : Reducer,
  relative : Reducer,
  count : Int32,
  tolerance : Tolerance,
) -> Decision? {
  let (check_error_stat, error_quantile) = match self {
    Elemwise => return None
    Maximum => ("max", None)
    Mean => ("mean", None)
    Median => ("median", None)
    Quantile(q) => ("quantile", Some(q))
  }
  let abs_diff = absolute.finish(self, count)
  let rel_diff = relative.finish(self, count)
  Some({
    check_error_stat,
    error_quantile,
    abs_diff,
    rel_diff,
    passed: abs_diff <= tolerance.atol || rel_diff <= tolerance.rtol,
  })
}

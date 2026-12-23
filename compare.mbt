// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from NVIDIA Polygraphy, polygraphy/comparator/compare.py.
// MoonTensorCheck reimplements the elementwise criterion in MoonBit and
// adds strict name matching, bounded diagnostics and ordered layer reports.

///|
#derive(ToJson)
pub struct Sample {
  index : Array[Int32]
  reference : Double
  actual : Double
  abs_diff : Double
  rel_diff : Double
}

///|
/// NaN differences are excluded from maxima. Counts cover the entire tensor,
/// while samples are limited to the first ten mismatches in row-major order.
#derive(ToJson)
pub struct Stats {
  count : Int32
  mismatches : Int32
  mismatch_ratio : Double
  nan_pairs : Int32
  inf_pairs : Int32
  max_abs_diff : Double?
  max_rel_diff : Double?
  max_abs_index : Array[Int32]?
  samples : Array[Sample]
}

///|
#derive(ToJson)
pub struct TensorInfo {
  dtype : String
  shape : Array[Int32]
}

///|
#derive(ToJson)
pub struct Check {
  name : String
  status : String
  reference : TensorInfo?
  actual : TensorInfo?
  stats : Stats?
}

///|
#derive(ToJson)
pub struct Report {
  passed : Bool
  first_failure : String?
  atol : Double
  rtol : Double
  equal_inf : Bool
  checks : Array[Check]
}

///|
fn coordinates(flat : Int32, shape : Array[Int32]) -> Array[Int32] {
  let index = Array::make(shape.length(), 0)
  let mut n = flat
  for i = shape.length() - 1; i >= 0; i = i - 1 {
    index[i] = n % shape[i]
    n = n / shape[i]
  }
  index
}

///|
fn measure(
  reference : Tensor,
  actual : Tensor,
  atol : Double,
  rtol : Double,
  equal_inf : Bool,
) -> Stats {
  let count = reference.data.length()
  let mut mismatches = 0
  let mut nan_pairs = 0
  let mut inf_pairs = 0
  let mut max_abs = -1.0
  let mut max_rel = -1.0
  let mut worst = -1
  let samples = []
  for i, expected in reference.data {
    let observed = actual.data[i]
    if expected.is_nan() || observed.is_nan() {
      nan_pairs += 1
    }
    if expected.is_inf() || observed.is_inf() {
      inf_pairs += 1
    }
    let abs_diff = if equal_inf && expected.is_inf() && observed == expected {
      0.0
    } else {
      (observed - expected).abs()
    }
    // Polygraphy uses the second operand as the reference, and substitutes
    // machine epsilon only at exact zeros, not at every small denominator.
    let denominator = if expected == 0.0 {
      2.220446049250313e-16
    } else {
      expected.abs()
    }
    let rel_diff = abs_diff / denominator
    if abs_diff > max_abs {
      max_abs = abs_diff
      worst = i
    }
    if rel_diff > max_rel {
      max_rel = rel_diff
    }
    // Express as a positive test so NaN cannot silently pass.
    if !(abs_diff <= atol || rel_diff <= rtol) {
      mismatches += 1
      if samples.length() < 10 {
        samples.push(Sample::{
          index: coordinates(i, reference.shape),
          reference: expected,
          actual: observed,
          abs_diff,
          rel_diff,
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
  }
}

///|
fn Tensor::info(self : Tensor) -> TensorInfo {
  { shape: self.shape.copy(), dtype: self.dtype, }
}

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
  guard atol.is_finite() && rtol.is_finite() && atol >= 0 && rtol >= 0 else {
    raise InvalidInput("atol and rtol must be finite and non-negative")
  }
  let checks : Array[Check] = []
  for name, expected in reference.entries {
    let observed = actual.entries.get(name)
    let (status, stats) = match observed {
      None => ("missing", None)
      Some(t) if t.shape != expected.shape => ("shape_mismatch", None)
      Some(t) => {
        let result = measure(expected, t, atol, rtol, equal_inf)
        (if result.mismatches == 0 { "pass" } else { "mismatch" }, Some(result))
      }
    }
    checks.push({
      name,
      status,
      reference: Some(expected.info()),
      actual: observed.map(t => t.info()),
      stats,
    })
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
    if c.status != "pass" {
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

// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from NVIDIA Polygraphy, polygraphy/comparator/compare.py.
// MoonTensorCheck reimplements the elementwise criterion in MoonBit and
// adds strict name matching, bounded diagnostics and ordered layer reports.

///|
const ZERO_DENOMINATOR = 2.220446049250313e-16

///|
priv struct Tolerance {
  atol : Double
  rtol : Double
  equal_inf : Bool
}

///|
fn Tolerance::new(
  atol~ : Double,
  rtol~ : Double,
  equal_inf~ : Bool,
) -> Tolerance raise InputError {
  guard atol.is_finite() && rtol.is_finite() && atol >= 0 && rtol >= 0 else {
    raise InvalidInput("atol and rtol must be finite and non-negative")
  }
  { atol, rtol, equal_inf, }
}

///|
/// A value type keeps the per-element comparison free of heap allocations
/// on the native backend.
#valtype
priv struct Difference {
  absolute : Double
  relative : Double
  passed : Bool
}

///|
fn Tolerance::evaluate(
  self : Tolerance,
  reference : Double,
  actual : Double,
) -> Difference {
  let absolute = if self.equal_inf && reference.is_inf() && actual == reference {
    0.0
  } else {
    (actual - reference).abs()
  }
  // Polygraphy replaces only exact zeros with machine epsilon.
  let denominator = if reference == 0.0 {
    ZERO_DENOMINATOR
  } else {
    reference.abs()
  }
  let relative = absolute / denominator
  // Both comparisons are false for NaN. Negating a pair of greater-than
  // comparisons would accidentally let NaN through.
  {
    absolute,
    relative,
    passed: absolute <= self.atol || relative <= self.rtol,
  }
}

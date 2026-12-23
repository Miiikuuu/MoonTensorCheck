// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/trt/profile.py. Validate and snapshot
// input bounds before a builder is available.

///|
/// The inclusive bounds and optimization point of one input in a profile.
#derive(ToJson)
pub struct ShapeRange {
  min : ReadOnlyArray[Int32]
  opt : ReadOnlyArray[Int32]
  max : ReadOnlyArray[Int32]
}

///|
/// Describe an execution tensor's dimensions or a shape tensor's values.
/// A single shape fixes all three selectors to the same point.
pub fn shape_range(
  opt : ReadOnlyArray[Int32],
  min? : ReadOnlyArray[Int32],
  max? : ReadOnlyArray[Int32],
) -> ShapeRange raise @mtc.InputError {
  let min = min.unwrap_or(opt)
  let max = max.unwrap_or(opt)
  guard min.length() == opt.length() && max.length() == opt.length() else {
    raise @mtc.InvalidInput("min/opt/max must have the same rank")
  }
  for i, n in opt {
    guard min[i] <= n && n <= max[i] else {
      raise @mtc.InvalidInput("expected min <= opt <= max at axis \{i}")
    }
  }
  { min, opt, max, }
}

///|
fn valid_name(name : String) -> Unit raise @mtc.InputError {
  guard !name.is_blank() && !name.contains("\u0000") else {
    raise @mtc.InvalidInput("expected a nonempty TensorRT name or path")
  }
}

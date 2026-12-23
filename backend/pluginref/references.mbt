// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/pluginref/references.py. Reference
// operators use row-major tensors with checked shape and axis handling.

///|
fn identity(
  _ : @onnx.Node,
  inputs : ArrayView[@mtc.Tensor?],
) -> Array[@mtc.Tensor] raise @mtc.InputError {
  guard inputs is [Some(x)] else {
    raise @mtc.InvalidInput("expected one input")
  }
  [x]
}

///|
fn floating(x : @mtc.Tensor) -> @mtc.DataType raise @mtc.InputError {
  guard @mtc.DataType::parse(x.dtype) is Some(kind) && kind.is_floating() else {
    raise @mtc.InvalidInput("expected floating-point data")
  }
  kind
}

///|
// Specialize the hot conversions without rounding through binary16.
#inline
fn narrow(kind : @mtc.DataType, x : Double) -> Double {
  match kind {
    F32 => Float::from_double(x).to_double()
    F64 => x
    _ => kind.round_float(x)
  }
}

///|
fn instance_normalization(
  node : @onnx.Node,
  inputs : ArrayView[@mtc.Tensor?],
) -> Array[@mtc.Tensor] raise @mtc.InputError {
  guard inputs is [Some(x), Some(scale), Some(bias)] && x.shape.length() >= 3 else {
    raise @mtc.InvalidInput("expected X[N,C,...], scale[C] and bias[C]")
  }
  let kind = floating(x)
  let channels = x.shape[1]
  for t in [scale, bias] {
    guard t.dtype == x.dtype && t.shape.length() == 1 && t.shape[0] == channels else {
      raise @mtc.InvalidInput(
        "\{t.name} must have shape [\{channels}] and dtype \{x.dtype}",
      )
    }
  }
  let mut epsilon = 1.0e-5
  for a in node.attributes {
    if a.name == "epsilon" {
      guard a.kind == "float" &&
        a.value is Number(e, ..) &&
        e.is_finite() &&
        e >= 0 else {
        raise @mtc.InvalidInput("expected a finite non-negative epsilon")
      }
      epsilon = e
    }
  }
  if x.data.is_empty() {
    return [x]
  }
  let count = x.shape[0] * channels
  let width = x.data.length() / count
  if kind is F32 &&
    fast_f32(x.data, scale.data, bias.data, count, width, epsilon) is Some(data) {
    return [{ ..x, data, }]
  }
  let raw = x.data[:]
  let means = FixedArray::make(count, 0.0)
  let denoms = FixedArray::make(count, 0.0)
  for row in 0..<count {
    let start = row * width
    let end = start + width
    let mut total = 0.0
    if kind is F32 {
      for i in start..<end {
        total += Float::from_double(raw[i]).to_double()
      }
    } else {
      for i in start..<end {
        total += narrow(kind, raw[i])
      }
    }
    let mean = narrow(kind, total / width.to_double())
    let mut squares = 0.0
    if kind is F32 {
      let center = Float::from_double(mean)
      for i in start..<end {
        let diff = Float::from_double(raw[i]) - center
        squares += (diff * diff).to_double()
      }
    } else {
      for i in start..<end {
        let delta = narrow(kind, narrow(kind, raw[i]) - mean)
        squares += delta * delta
      }
    }
    let variance = narrow(kind, squares / width.to_double())
    means[row] = mean
    denoms[row] = narrow(kind, narrow(kind, variance + epsilon).sqrt())
  }
  let data = if count == 1 && kind is F32 {
    let mean = Float::from_double(means[0])
    let denom = Float::from_double(denoms[0])
    let a = Float::from_double(scale.data[0])
    let b = Float::from_double(bias.data[0])
    ReadOnlyArray::makei(raw.length(), i => {
      (a * (Float::from_double(raw[i]) - mean) / denom + b).to_double()
    })
  } else {
    let scales = scale.data
    let offsets = bias.data
    ReadOnlyArray::makei(raw.length(), i => {
      let row = i / width
      let c = row % channels
      let diff = narrow(kind, narrow(kind, raw[i]) - means[row])
      let scaled = narrow(kind, narrow(kind, scales[c]) * diff)
      narrow(
        kind,
        narrow(kind, scaled / denoms[row]) + narrow(kind, offsets[c]),
      )
    })
  }
  [{ ..x, data, }]
}

///|
// A run of consecutive reduced dimensions can be processed as one span.
// Retain strides only for dimensions outside the reduction.
priv struct Groups {
  kept : Array[(Int32, Int32)]
  count : Int32
  width : Int32
  span : Int32
}

///|
fn groups(
  shape : ReadOnlyArray[Int32],
  axes : Array[Int32],
  length : Int32,
) -> Groups raise @mtc.InputError {
  let rank = shape.length()
  let mask = FixedArray::make(rank, false)
  for raw in axes {
    let axis = if raw < 0 { raw + rank } else { raw }
    guard axis >= 0 && axis < rank && !mask[axis] else {
      raise @mtc.InvalidInput(
        "invalid or repeated axis \{raw} for rank \{rank}",
      )
    }
    mask[axis] = true
  }
  if length == 0 {
    return { kept: [], count: 0, width: 0, span: 0, }
  }
  let mut stride = 1
  let mut span = 1
  let mut count = 1
  let kept = []
  for i = rank - 1; i >= 0; i = i - 1 {
    if mask[i] {
      if kept.is_empty() {
        span *= shape[i]
      }
    } else if shape[i] > 1 {
      kept.push((shape[i], stride))
      count *= shape[i]
    }
    stride *= shape[i]
  }
  { kept, count, width: length / count, span, }
}

///|
fn Groups::regular(self : Groups) -> Bool {
  let mut expected = self.span
  for (size, stride) in self.kept {
    if stride != expected {
      return false
    }
    expected *= size
  }
  true
}

///|
fn Groups::index(self : Groups, offset : Int32) -> Int32 {
  let mut result = 0
  let mut base = 1
  for (dim, stride) in self.kept {
    result += offset / stride % dim * base
    base *= dim
  }
  result
}

///|
fn mean_variance_normalization(
  node : @onnx.Node,
  inputs : ArrayView[@mtc.Tensor?],
) -> Array[@mtc.Tensor] raise @mtc.InputError {
  guard inputs is [Some(x)] else {
    raise @mtc.InvalidInput("expected one input")
  }
  let kind = floating(x)
  let mut axes = [0, 2, 3]
  for a in node.attributes {
    if a.name == "axes" {
      guard a.kind == "ints" else {
        raise @mtc.InvalidInput("expected integer axes")
      }
      axes = @json.from_json(a.value) catch {
        _ => raise @mtc.InvalidInput("invalid normalization axes")
      }
    }
  }
  let layout = groups(x.shape, axes, x.data.length())
  if x.data.is_empty() {
    return [x]
  }
  let raw = x.data[:]
  if kind is F32 &&
    layout.regular() &&
    fast_f32(x.data, [], [], layout.count, layout.span, 1.0e-9) is Some(data) {
    return [{ ..x, data, }]
  }
  let means = FixedArray::make(layout.count, 0.0)
  let squares = FixedArray::make(layout.count, 0.0)
  for start = 0; start < raw.length(); start = start + layout.span {
    let group = layout.index(start)
    let mut sum = means[group]
    let mut sum_sq = squares[group]
    if kind is F32 {
      for i in start..<(start + layout.span) {
        let sample = Float::from_double(raw[i])
        sum += sample.to_double()
        sum_sq += (sample * sample).to_double()
      }
    } else {
      for i in start..<(start + layout.span) {
        let sample = narrow(kind, raw[i])
        sum += sample
        sum_sq += narrow(kind, sample * sample)
      }
    }
    means[group] = sum
    squares[group] = sum_sq
  }
  let width = layout.width.to_double()
  for g in 0..<layout.count {
    let mean = narrow(kind, means[g] / width)
    let second = narrow(kind, squares[g] / width)
    let variance = narrow(kind, second - narrow(kind, mean * mean))
    means[g] = mean
    squares[g] = narrow(kind, narrow(kind, variance.sqrt()) + 1.0e-9)
  }
  let data = if layout.count == 1 && kind is F32 {
    let mean = Float::from_double(means[0])
    let denom = Float::from_double(squares[0])
    ReadOnlyArray::makei(raw.length(), i => {
      ((Float::from_double(raw[i]) - mean) / denom).to_double()
    })
  } else {
    let mut group = 0
    let mut next = 0
    ReadOnlyArray::makei(raw.length(), i => {
      if i == next {
        group = layout.index(i)
        next += layout.span
      }
      let diff = narrow(kind, narrow(kind, raw[i]) - means[group])
      narrow(kind, diff / squares[group])
    })
  }
  [{ ..x, data, }]
}

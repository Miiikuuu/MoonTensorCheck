// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy PerceptualMetricsCompareFunc in comparator/compare.py.
// Normalize and pack directly into the NCHW buffers used by ONNX Runtime.

///|
priv struct Layout {
  batch : Int32
  channels : Int32
  height : Int32
  width : Int32
  interleaved : Bool
}

///|
fn image_layout(t : @mtc.Tensor) -> Layout raise @mtc.InputError {
  let (batch, a, b, c) = match t.shape[:] {
    [a, b, c] => (1, a, b, c)
    [n, a, b, c] => (n, a, b, c)
    _ => raise @mtc.InvalidInput("\{t.name}: LPIPS expects rank 3 or 4 images")
  }
  let interleaved = c <= 3
  let (channels, height, width) = if interleaved {
    (c, a, b)
  } else {
    (a, b, c)
  }
  // The second 3x3 pool in AlexNet needs at least 31 pixels per side.
  guard batch > 0 && channels > 0 && height >= 31 && width >= 31 else {
    raise @mtc.InvalidInput(
      "\{t.name}: LPIPS needs nonempty images of at least 31 x 31 pixels",
    )
  }
  guard t.data.length() / channels <= @int.MAX_VALUE / 12 else {
    raise @mtc.InvalidInput("\{t.name}: packed LPIPS image exceeds byte limit")
  }
  { batch, channels, height, width, interleaved, }
}

///|
/// Each side uses its own extrema over all images and channels. Preserve
/// Polygraphy's float32 rounding before and after the optional division.
fn pack_image(
  t : @mtc.Tensor,
  name : String,
) -> @mtc.PackedTensor raise @mtc.InputError {
  let layout = image_layout(t)
  let mut low = Float::from_double(t.data[0])
  let mut high = low
  for i, value in t.data {
    let x = Float::from_double(value)
    guard x.is_finite() else {
      raise @mtc.InvalidInput(
        "\{t.name}: LPIPS requires finite float32 values, invalid \{name}[\{i}]",
      )
    }
    if x < low {
      low = x
    }
    if x > high {
      high = x
    }
  }
  let divide = high > 1
  if divide {
    high = high / 255
    low = low / 255
  }
  let rescale = low >= 0 && high <= 1
  let plane = layout.height * layout.width
  let pixels = layout.batch * plane
  let dst = @buffer.Buffer(capacity=pixels * 12)
  let channels = layout.channels
  let step = if layout.interleaved { channels } else { 1 }
  for batch in 0..<layout.batch {
    for c in 0..<3 {
      let source = if c < channels { c } else { channels - 1 }
      let base = batch * plane * channels +
        (if layout.interleaved { source } else { source * plane })
      for i in 0..<plane {
        let raw = Float::from_double(t.data[base + i * step])
        let x = if divide { raw / 255 } else { raw }
        dst.write_float_le(if rescale { x * 2 - 1 } else { x })
      }
    }
  }
  @mtc.PackedTensor::new(dst.to_bytes(), name~, dtype=F32, shape=[
    layout.batch,
    3,
    layout.height,
    layout.width,
  ])
}

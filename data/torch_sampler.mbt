// SPDX-License-Identifier: Apache-2.0
//
// CPU sequences checked against torch.Generator with manual_seed and
// Polygraphy's ArraySampler. This module has no Python or libtorch import.

///|
#inline
fn Sampler::unit_float(self : Sampler) -> Double {
  (self.word() & 0xffffffU).to_double() / 16777216.0
}

///|
fn Sampler::torch_values(
  self : Sampler,
  size : Int32,
  dtype : @datatype.DataType,
  low : Double,
  high : Double,
) -> ReadOnlyArray[Double] {
  match dtype {
    F64 =>
      ReadOnlyArray::makei(size, _ => {
        (self.word64() & 0x1fffffffffffffUL).to_double() / 9007199254740992.0
      })
    F32 => ReadOnlyArray::makei(size, _ => self.unit_float())
    F16 | BF16 =>
      ReadOnlyArray::makei(size, _ => {
        // PyTorch CPU rounds a float32 draw to the destination type.
        // A rounded upper endpoint wraps to zero without an extra draw.
        let value = dtype.round_float(self.unit_float())
        if value == 1.0 {
          0.0
        } else {
          value
        }
      })
    _ => {
      let start = low.to_int64()
      let width = (high.to_int64() - start + 1L).reinterpret_as_uint64()
      // Draw order depends on the inclusive interval, not the element
      // type. Even a singleton range consumes a word per element.
      if width < 0x10000000UL {
        let span = width.to_uint()
        ReadOnlyArray::makei(size, _ => low + (self.word() % span).to_double())
      } else {
        ReadOnlyArray::makei(size, _ => {
          let offset = (self.word64() % width).reinterpret_as_int64()
          (start + offset).to_double()
        })
      }
    }
  }
}

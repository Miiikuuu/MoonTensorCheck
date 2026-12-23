// SPDX-License-Identifier: Apache-2.0

///|
/// Round a floating-point value to the requested storage precision. Integer
/// dtypes leave the value untouched and require a separate accepts check.
pub fn DataType::round_float(self : DataType, x : Double) -> Double {
  match self {
    F16 => decode_float16(encode_float16(x))
    F32 => Float::from_double(x).to_double()
    BF16 => {
      let word = Float::from_double(x).reinterpret_as_uint()
      let rounded = if x.is_nan() {
        word | 0x00400000U
      } else {
        word + 0x7fffU + ((word >> 16) & 1U)
      }
      Float::reinterpret_from_uint(rounded & 0xffff0000U).to_double()
    }
    _ => x
  }
}

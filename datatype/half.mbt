// SPDX-License-Identifier: Apache-2.0

///|
/// Expand an IEEE 754 binary16 bit pattern exactly, preserving signed zero.
pub fn decode_float16(bits : UInt16) -> Double {
  let raw = bits.to_int()
  let exponent = (raw >> 10) & 31
  let frac = raw & 0x3ff
  if exponent == 0 {
    let magnitude = frac.to_double() * 5.9604644775390625e-8
    return if (raw & 0x8000) != 0 { -magnitude } else { magnitude }
  }
  let sign = (bits.to_uint64() & 0x8000UL) << 48
  let adjusted = if exponent == 31 { 2047 } else { exponent + 1008 }
  (sign | (adjusted.to_uint64() << 52) | (frac.to_uint64() << 42)).reinterpret_as_double()
}

///|
/// Round binary64 directly to binary16, nearest with ties to even. Avoid
/// double rounding via float32 near normal and subnormal boundaries.
pub fn encode_float16(value : Double) -> UInt16 {
  let bits = value.reinterpret_as_uint64()
  let sign = ((bits >> 48) & 0x8000UL).to_int()
  let exponent = ((bits >> 52) & 0x7ffUL).to_int() - 1023
  let fraction = bits & 0x000fffffffffffffUL
  if exponent > 15 {
    let code = if value.is_nan() { 0x7e00 } else { 0x7c00 }
    return (sign | code).to_uint16()
  }
  if exponent < -25 {
    return sign.to_uint16()
  }
  let (mantissa, shift, base) = if exponent < -14 {
    (fraction | (1UL << 52), 28 - exponent, 0)
  } else {
    (fraction, 42, (exponent + 15) << 10)
  }
  let kept = mantissa >> shift
  let tail = mantissa - (kept << shift)
  let halfway = 1UL << (shift - 1)
  let round_up = tail > halfway || (tail == halfway && (kept & 1UL) == 1UL)
  let rounded = kept.to_int() + (if round_up { 1 } else { 0 })
  (sign | (base + rounded)).to_uint16()
}

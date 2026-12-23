// SPDX-License-Identifier: Apache-2.0

///|
priv struct Scale {
  divisor : Double
  reciprocal : UInt64
  bits : Int32
}

///|
/// Build the leading 64 bits of 1 / 10^places by long division once.
/// Factor out 2^places so that even 2 * 5^27 fits in a UInt64.
let scales : ReadOnlyArray[Scale] = ReadOnlyArray::makei(27, i => {
  let mut d = 5UL
  for _ in 0..<i {
    d *= 5UL
  }
  let bits = 64 - d.clz()
  let mut remainder = 1UL << (bits - 1)
  let mut reciprocal = 0UL
  for _ in 0..<64 {
    remainder *= 2UL
    reciprocal = reciprocal << 1
    if remainder >= d {
      remainder -= d
      reciprocal += 1UL
    }
  }
  let places = i + 1
  {
    divisor: d.to_double() * (1UL << places).to_double(),
    reciprocal,
    bits: bits + places,
  }
})

///|
/// For an already validated JSON token, avoid a second general-purpose
/// parse of ordinary decimal numbers. Preserve signed zero. Longer
/// mantissas and extreme exponents use the standard library conversion.
fn decimal_value(token : StringView) -> Double raise {
  let negative = token[0] == '-'
  let start = if negative { 1 } else { 0 }
  let end = token.length()
  if end - start > 25 {
    return @string.parse_double(token)
  }
  let mut point = -1
  let mut exponent = 0
  let mut m = 0UL
  let digits_end = for i in start..<end {
    match token[i] {
      '.' => point = i
      'e' | 'E' => {
        let sign = token[i + 1]
        let j = if sign == '+' || sign == '-' { i + 2 } else { i + 1 }
        if end - j > 3 {
          return @string.parse_double(token)
        }
        for k in j..<end {
          exponent = exponent * 10 + token[k].to_int() - '0'
        }
        if sign == '-' {
          exponent = -exponent
        }
        break i
      }
      digit => {
        // At most 19 digits fit unconditionally in a UInt64.
        if i - start >= 19 && (point < 0 || i - start >= 20) {
          return @string.parse_double(token)
        }
        m = m * 10UL + (digit.to_int() - '0').to_uint64()
      }
    }
  } nobreak {
    end
  }
  let places = (if point < 0 { 0 } else { digits_end - point - 1 }) - exponent
  let value = if places == 0 || m == 0UL {
    m.to_double()
  } else if places < 0 || places > scales.length() {
    return @string.parse_double(token)
  } else {
    let scale = scales[places - 1]
    if m <= 9007199254740992UL && places <= 22 {
      // Both operands are exactly representable. Only the division rounds.
      m.to_double() / scale.divisor
    } else {
      // The reciprocal is floor(2^(63+bits) / divisor). Normalizing m to
      // 64 bits and taking the high product discards <1 unit for each of
      // the two truncations. The exact scaled quotient is in [hi, hi+2).
      // Use it only if both endpoints round to the same double. The final
      // power-of-two scaling is exact throughout this limited range.
      let shift = m.clz()
      let hi = (m << shift).mul_hi(scale.reciprocal)
      let rounded = hi.to_double()
      if rounded != (hi + 2UL).to_double() {
        return @string.parse_double(token)
      }
      let scale_exponent = 1024 - scale.bits - shift
      rounded * (scale_exponent.to_uint64() << 52).reinterpret_as_double()
    }
  }
  if negative {
    -value
  } else {
    value
  }
}

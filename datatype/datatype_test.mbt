// SPDX-License-Identifier: Apache-2.0

///|
test "all binary16 payloads round trip except NaN payload details" {
  for i in 0..<65536 {
    let raw = i.to_uint16()
    let x = @datatype.decode_float16(raw)
    let encoded = @datatype.encode_float16(x)
    if (i & 0x7fff) > 0x7c00 {
      assert_true(x.is_nan() && @datatype.decode_float16(encoded).is_nan())
    } else {
      assert_true(raw == encoded)
    }
  }
}

///|
test "halfway rounding, underflow, signed zero and overflow" {
  for
    (x, bits) in [
      (1.00048828125, 0x3c00),
      (1.0004882812500002, 0x3c01),
      (1.00146484375, 0x3c02),
      (65504.0, 0x7bff),
      (65520.0, 0x7c00),
      (-0.0, 0x8000),
      (2.98023223876953125e-8, 0),
      (-5.9604644775390625e-8, 0x8001),
    ] {
    assert_true(@datatype.encode_float16(x).to_int() == bits)
  }
  assert_true(@datatype.decode_float16(0x7c00) == @double.infinity)
}

///|
test "integral bounds and canonical names" {
  for
    (name, lo, hi, size) in [
      ("bool", 0.0, 1.0, 1),
      ("uint8", 0.0, 255.0, 1),
      ("int8", -128.0, 127.0, 1),
      ("uint16", 0.0, 65535.0, 2),
      ("int16", -32768.0, 32767.0, 2),
      ("uint32", 0.0, 4294967295.0, 4),
      ("int32", -2147483648.0, 2147483647.0, 4),
      ("uint64", 0.0, 9007199254740991.0, 8),
      ("int64", -9007199254740991.0, 9007199254740991.0, 8),
    ] {
    let t = @datatype.DataType::parse(name).unwrap()
    assert_true(t.name() == name && t.itemsize() == size && !t.is_floating())
    assert_true(t.accepts(lo) && t.accepts(hi))
    for bad in [lo - 1.0, hi + 1.0, @double.infinity, @double.not_a_number, 0.1] {
      assert_false(t.accepts(bad))
    }
  }
}

///|
test "bfloat16 rounds float32 ties to even and preserves nonfinite values" {
  let bf = @datatype.DataType::BF16
  assert_true(bf.round_float(1.00390625) == 1.0)
  assert_true(bf.round_float(1.01171875) == 1.015625)
  assert_true(bf.round_float(-1.01171875) == -1.015625)
  assert_true(bf.round_float(@double.not_a_number).is_nan())
  assert_true(bf.round_float(@double.infinity) == @double.infinity)
  assert_true(bf.round_float(@double.neg_infinity) == @double.neg_infinity)
}

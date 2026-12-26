// SPDX-License-Identifier: Apache-2.0

///|
test "TensorProto accepts mixed packed and unpacked fields in wire order" {
  let i32 = @onnx.load_tensor(
    b"\x0a\x01\x03\x10\x06\x28\x02\x2a\x02\x03\x04\x42\x01x",
    fallback_name="ignored",
  )
  assert_eq(i32.name, "x")
  assert_true(i32.shape == [3])
  assert_true(i32.unpack().data == [2, 3, 4])
  let fp = @onnx.load_tensor(
    b"\x10\x01\x25\x00\x00\x80\x3f",
    fallback_name="scale",
  )
  assert_eq(fp.name, "scale")
  assert_true(fp.shape.is_empty() && fp.unpack().data == [1.0])
  let empty = @onnx.load_tensor(b"\x08\x02\x08\x00\x10\x01")
  assert_true(empty.shape == [2, 0] && empty.data.is_empty())
  assert_eq(empty.name, "array")
}

///|
test "the packed path preserves 64-bit values outside exact Double precision" {
  let all_bits = b"\xff\xff\xff\xff\xff\xff\xff\xff"
  let number = b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01"
  let packet = @onnx.load_tensor(b"\x10\x0d\x58" + number)
  assert_eq(packet.data, all_bits)
  assert_true(packet.dtype is U64)
  ignore(@test.expect_error(() => packet.unpack()))
  let decoded = @onnx.load_tensor(@onnx.save_tensor(packet))
  assert_true(decoded.data == all_bits)
  assert_eq(decoded.name, "array")
  assert_true(decoded.dtype is U64 && decoded.shape.is_empty())
}

///|
test "standalone tensor decoding rejects ambiguous and non-inline inputs" {
  for
    raw in [
      b"", // no type
       b"\x10\x08\x32\x01x", // string
       b"\x10\x01\x4a\x02\x00\x00", // truncated scalar
       b"\x10\x01\x22\x03abc", // partial packed float
       b"\x10\x01\x2a\x01\x00", // int32 field on float
       b"\x10\x01\x22\x04abcd\x4a\x04abcd", // typed and raw
       b"\x10\x01\x4a\x04abcd\x4a\x04abcd", // duplicate raw
       b"\x10\x01\x4a\x04abcd\x42\x01\xff", // malformed name
       b"\x10\x01\x4a\x04abcd\x1a\x00", // segment
       b"\x10\x01\x4a\x04abcd\x6a\x00", // external_data
       b"\x10\x01\x4a\x04abcd\x70\x01", // data_location
       b"\x10\x06\x2a\x01\x80", // truncated varint
       b"\x10\x09\x28\x02", // Boolean 2
       b"\x10\x09\x4a\x01\x02", // raw Boolean 2
       b"\x08\xff\xff\xff\xff\x7f\x10\x01", // excessive dimension
    ] {
    ignore(@test.expect_error(() => @onnx.load_tensor(raw)))
  }
  let invalid = @mtc.PackedTensor::new(b"\x02", name="bad", dtype=Boolean, shape=[])
  ignore(@test.expect_error(() => @onnx.save_tensor(invalid)))
}

// SPDX-License-Identifier: Apache-2.0

///|
test "ONNX numeric type codes round-trip through the raw tensor API" {
  for code in 0..<=23 {
    if code == 0 || code == 8 || code == 14 || code == 15 || code > 16 {
      assert_true(@moon_tensor_check.DataType::from_onnx(code) is None)
      continue
    }
    let dtype = @moon_tensor_check.DataType::from_onnx(code).unwrap()
    assert_eq(dtype.onnx(), code)
    let t : @moon_tensor_check.Tensor = {
      name: "values",
      dtype: dtype.name(),
      shape: [2],
      data: [0.0, 1.0],
    }
    let bytes = @moon_tensor_check.tensor_bytes(t)
    assert_eq(bytes.length(), 2 * dtype.itemsize())
    let decoded = @moon_tensor_check.tensor_from_bytes(
      bytes,
      name=t.name,
      shape=t.shape,
      dtype~,
    )
    assert_true(decoded.data == t.data && decoded.dtype == t.dtype)
  }
}

///|
test "raw storage supports scalars, empty arrays, BF16 and big endian column-major" {
  let t = @moon_tensor_check.tensor_from_bytes(
    b"\x3f\x80\x40\x40\x40\x00\x40\x80",
    name="bf",
    shape=[2, 2],
    dtype=BF16,
    big_endian=true,
    column_major=true,
  )
  assert_true(t.data == [1.0, 2.0, 3.0, 4.0])
  assert_eq(
    @moon_tensor_check.tensor_bytes(t),
    b"\x80\x3f\x00\x40\x40\x40\x80\x40",
  )
  let scalar = @moon_tensor_check.tensor_from_bytes(
    b"\xff",
    name="x",
    shape=[],
    dtype=I8,
  )
  assert_true(scalar.data == [-1.0])
  let empty = @moon_tensor_check.tensor_from_bytes(
    b"",
    name="x",
    shape=[0, 3],
    dtype=F32,
  )
  assert_eq(@moon_tensor_check.tensor_bytes(empty), b"")
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.tensor_from_bytes(
        b"\xff",
        name="x",
        shape=[],
        dtype=I16,
      )
    }),
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.tensor_from_bytes(b"\xff", name="", shape=[], dtype=U8)
    }),
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.tensor_from_bytes(
        b"\xff\xff\xff\xff\xff\xff\xff\xff",
        name="y",
        shape=[],
        dtype=U64,
      )
    }),
  )
}

///|
test "packed native input validation checks lengths, order, names, symbols and dtypes" {
  let meta = @moon_tensor_check.metadata([
    @moon_tensor_check.spec("x", "float32", [Symbol("b")]),
    @moon_tensor_check.spec("y", "int32", [Symbol("b")]),
  ])
  let x = @moon_tensor_check.PackedTensor::new(
    b"\x00\x00\x00\x40",
    name="x",
    dtype=F32,
    shape=[1],
  )
  let y = @moon_tensor_check.PackedTensor::new(
    b"\x01\x00\x00\x00",
    name="y",
    dtype=I32,
    shape=[1],
  )
  let sorted = @moon_tensor_check.check_packed_inputs(meta, [y, x])
  assert_eq(sorted[0].name, "x")
  assert_true(sorted[0].unpack().data == [2.0])
  assert_eq(
    @moon_tensor_check.PackedTensor::from_tensor(y.unpack()).data,
    y.data,
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.PackedTensor::new(b"\x00", name="x", dtype=F32, shape=[
        1,
      ])
    }),
  )
  for
    invalid in [
      [x, x],
      [y],
      [
        x,
        y,
        @moon_tensor_check.PackedTensor::new(b"", name="z", dtype=F32, shape=[0]),
      ],
      [
        x,
        @moon_tensor_check.PackedTensor::new(b"", name="y", dtype=I32, shape=[0]),
      ],
      [
        x,
        @moon_tensor_check.PackedTensor::new(y.data, name="y", dtype=F32, shape=[
          1,
        ]),
      ],
    ] {
    ignore(
      @test.expect_error(() => {
        @moon_tensor_check.check_packed_inputs(meta, invalid)
      }),
    )
  }
}

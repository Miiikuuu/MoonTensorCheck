// SPDX-License-Identifier: Apache-2.0

///|
test "NPY floats and integers keep shape and precision across backends" {
  for
    (dtype, data) in [
      ("float16", [-0.0, 5.9604644775390625e-8, 65504.0]),
      ("float32", [0.5, -1.0, 2.0]),
      ("float64", [-1.0, 1.0e-300, 1.0e300]),
      ("bool", [0.0, 1.0, 1.0]),
      ("int8", [-128.0, 0.0, 127.0]),
      ("uint8", [0.0, 1.0, 255.0]),
      ("int16", [-32768.0, 0.0, 32767.0]),
      ("uint16", [0.0, 1.0, 65535.0]),
      ("int32", [-2147483648.0, 0.0, 2147483647.0]),
      ("uint32", [0.0, 1.0, 4294967295.0]),
      ("int64", [-9007199254740991.0, 1.0, 9007199254740991.0]),
      ("uint64", [0.0, 1.0, 9007199254740991.0]),
    ] {
    let tensor : @moon_tensor_check.Tensor = {
      name: "values",
      dtype,
      shape: [1, 3],
      data: ReadOnlyArray::from_array(data),
    }
    let bytes = @moon_tensor_check.save_npy(tensor)
    let restored = @moon_tensor_check.load_npy(bytes, name="values")
      .get("values")
      .unwrap()
    assert_true(restored.dtype == dtype && restored.shape == tensor.shape)
    for i, x in data {
      assert_true(
        restored.data[i].reinterpret_as_uint64() == x.reinterpret_as_uint64(),
      )
    }
  }
}

///|
test "stored and compressed NPZ retain order and respect byte and member limits" {
  let inputs = @moon_tensor_check.from_tensors([
    { name: "block/层", shape: [], dtype: "float32", data: [42], },
    { name: "empty", shape: [0, 5], dtype: "float64", data: [], },
    {
      name: "integers",
      shape: [4096],
      dtype: "int32",
      data: ReadOnlyArray::makei(4096, i => (i % 4).to_double()),
    },
  ])
  for compressed in [false, true] {
    let bytes = @moon_tensor_check.save_npz(inputs, compressed~)
    let result = @moon_tensor_check.load_npz(bytes)
    assert_true(
      result.tensors().map(i => i.name) == ["block/层", "empty", "integers"],
    )
    assert_true(
      @moon_tensor_check.compare(inputs, result, atol=0, rtol=0).passed,
    )
    ignore(
      @test.expect_error(() => @moon_tensor_check.load_npz(bytes, max_entries=2)),
    )
    ignore(
      @test.expect_error(() => {
        @moon_tensor_check.load_npz(bytes, max_uncompressed_bytes=64)
      }),
    )
  }
}

///|
test "every truncated NPY prefix is rejected before allocation" {
  let tensor : @moon_tensor_check.Tensor = {
    name: "value",
    dtype: "float64",
    shape: [2],
    data: [-1, @double.infinity],
  }
  let bytes = @moon_tensor_check.save_npy(tensor)
  for n in 0..<bytes.length() {
    ignore(@test.expect_error(() => @moon_tensor_check.load_npy(bytes[:n])))
  }
  let loaded = @moon_tensor_check.load_npy(bytes)
  assert_true(loaded.get("array").unwrap().data[1] == @double.infinity)
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.save_npy({ ..tensor, dtype: "bfloat16", })
    }),
  )
}

// SPDX-License-Identifier: Apache-2.0

///|
test "only an ATC node and numeric slot prefix are removed" {
  assert_eq(output_name("Plus214:0:Plus214_Output_0"), "Plus214_Output_0")
  assert_eq(output_name("residual:13:scores:0"), "scores:0")
  for
    raw in [
      "plain", "tensor:0", ":0:missing_node", "a:1:", "a::b", "a:b:c", "a:-1:b",
    ] {
    assert_eq(output_name(raw), raw)
  }
  assert_eq(binding("x:0:y", [0, 2, 4], normalize=false).name, "x:0:y")
}

///|
test "static dense OM metadata preserves scalar types and layouts" {
  let types : Array[(Int32, @mtc.DataType)] = [
    (0, F32),
    (1, F16),
    (2, I8),
    (3, I32),
    (4, U8),
    (6, I16),
    (7, U16),
    (8, U32),
    (9, I64),
    (10, U64),
    (11, F64),
    (12, Boolean),
    (27, BF16),
  ]
  for pair in types {
    let (code, dtype) = pair
    let item = binding("a", [code, 2, dtype.itemsize()], normalize=false)
    assert_eq(item.dtype, dtype.name())
    assert_true(item.shape.is_empty())
  }
  for
    pair in [(0, "NCHW"), (1, "NHWC"), (2, "ND"), (27, "NDHWC"), (30, "NCDHW")] {
    let (code, format) = pair
    let item = binding("node:0:value", [0, code, 24, 2, 3], normalize=true)
    assert_true(item.shape == [2, 3])
    assert_eq(item.name, "value")
    assert_eq(item.raw_name, "node:0:value")
    assert_eq(item.format, format)
  }
}

///|
test "invalid shapes and storage are rejected without allocating" {
  let invalid : Array[FixedArray[Int32]] = [
    [],
    [29, 2, 1],
    [0, 3, 4],
    [0, 2, 8],
    [0, 2, 0, 0],
    [1, 2, 8, -1, 4],
    [0, 2, 0, 65536, 65536],
    [0, 2, 4, 0x7fffffff],
  ]
  for info in invalid {
    ignore(@test.expect_error(() => binding("a", info, normalize=false)))
  }
  for name in [" ", "ascend_mbatch_shape_data", "ascend_dynamic_aipp_data"] {
    ignore(@test.expect_error(() => binding(name, [0, 2, 4], normalize=false)))
  }
}

///|
test "batched inputs share an extent and are ordered by name" {
  let model : ModelInfo = {
    inputs: [
      binding("bias", [0, 2, 8, 2], normalize=false),
      binding("left", [0, 2, 32, -1, 2], normalize=false, max_batch=4),
      binding("right", [0, 2, 32, -1, 2], normalize=false, max_batch=4),
    ],
    outputs: [],
    batches: [1, 2, 4],
  }
  let metadata = model.input_metadata()
  let bias = @mtc.PackedTensor::new(Bytes::make(8, 0), name="bias", dtype=F32, shape=[
    2,
  ])
  let port = (name, n) => {
    @mtc.PackedTensor::new(Bytes::make(n * 8, 0), name~, dtype=F32, shape=[n, 2])
  }
  let left = port("left", 4)
  let right = port("right", 4)
  let inputs = @mtc.check_packed_inputs(metadata, [right, left, bias])
  assert_true(inputs.map(x => x.name) == ["bias", "left", "right"])
  assert_eq(model.batch(i => inputs[i].shape[0]), 4)
  ignore(
    @test.expect_error(() => {
      @mtc.check_packed_inputs(metadata, [bias, left, port("right", 2)])
    }),
  )
  ignore(@test.expect_error(() => model.batch(_ => 3)))
}

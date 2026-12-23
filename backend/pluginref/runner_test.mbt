// SPDX-License-Identifier: Apache-2.0

///|
// Identity from float32[1,2] x to y. No ONNX or Python installation needed.
let model_bytes = b"\x08\x09\x3a\x3f\x0a\x10\x0a\x01\x78\x12\x01\x79\x22\x08\x49\x64\x65\x6e\x74\x69\x74\x79\x12\x01\x78\x5a\x13\x0a\x01\x78\x12\x0e\x0a\x0c\x08\x01\x12\x08\x0a\x02\x08\x01\x0a\x02\x08\x02\x62\x13\x0a\x01\x79\x12\x0e\x0a\x0c\x08\x01\x12\x08\x0a\x02\x08\x01\x0a\x02\x08\x02\x42\x04\x0a\x00\x10\x11"

///|
fn feed() -> @mtc.Tensors raise @mtc.InputError {
  @mtc.from_tensors([
    { name: "x", shape: [1, 2], dtype: "float32", data: [2.0, -5.0], },
  ])
}

///|
test "custom references are local, domain-specific and frozen while active" {
  let model = @onnx.parse(model_bytes)
  let table = @pluginref.registry()
  let runner = @pluginref.runner(model, references=table)
  assert_false(runner.is_active())
  runner.activate()
  defer runner.deactivate()
  ignore(@test.expect_error(() => table.register("Identity", (_, _) => [])))
  table.register("Identity", (_, _) => [], replace=true)
  let before = runner.infer(feed())
  assert_true(before.outputs.get("y").unwrap().data == [2.0, -5.0])
  assert_true(before.runtime is Some(_))
  runner.deactivate()
  ignore(@test.expect_error(() => runner.with_session(r => r.infer(feed()))))
  assert_false(runner.is_active())
  let other = @pluginref.runner(model)
  let result = other.with_session(r => r.infer(feed()))
  assert_true(result.outputs.get("y").unwrap().data == [2.0, -5.0])
}

///|
test "custom kernel receives optional inputs, operator attributes and ordered outputs" {
  let source = @onnx.parse(model_bytes)
  let model = source.rewrite(
    [
      {
        name: "test",
        op: "ExpandPair",
        domain: "sample",
        inputs: ["x", ""],
        outputs: ["unused", "y"],
        attributes: { "weight": Integer(7L) },
      },
    ],
    remove=[0],
    opsets={ "sample": 1 },
  )
  let table = @pluginref.registry(defaults=false)
  let runner = @pluginref.runner(model, references=table)
  table.register("ExpandPair", (_, _) => [])
  ignore(@test.expect_error(() => runner.activate()))
  table.register(
    "ExpandPair",
    (node, args) => {
      guard args is [Some(x), None] && node.attributes[0].name == "weight" else {
        raise @mtc.InvalidInput("unexpected arguments")
      }
      [x, { ..x, data: [x.data[1], x.data[0]], }]
    },
    domain="sample",
  )
  let result = runner.with_session(r => r.infer(feed()))
  assert_true(result.outputs.get("y").unwrap().data == [-5.0, 2.0])
  assert_true(result.outputs.get("unused") is None)
  table.register(
    "ExpandPair",
    (_, _) => {
      [
        { name: "", dtype: "float32", shape: [2], data: [1.0, 2.0], },
        { name: "", dtype: "float32", shape: [2], data: [1.0, 2.0], },
      ]
    },
    domain="sample",
    replace=true,
  )
  ignore(@test.expect_error(() => runner.with_session(r => r.infer(feed()))))
}

///|
test "mean variance handles negative axes and rejects duplicates" {
  let source = @onnx.parse(model_bytes)
  for axes in [[-1L], [0L, 0L], [2L]] {
    let model = source.rewrite(
      [
        {
          name: "center",
          op: "MeanVarianceNormalization",
          domain: "",
          inputs: ["x"],
          outputs: ["y"],
          attributes: { "axes": Integers(ReadOnlyArray::from_array(axes)) },
        },
      ],
      remove=[0],
    )
    let runner = @pluginref.runner(model)
    if axes == [-1L] {
      let result = runner.with_session(r => r.infer(feed()))
      assert_true(result.outputs.get("y").unwrap().data == [1.0, -1.0])
    } else {
      ignore(
        @test.expect_error(() => runner.with_session(r => r.infer(feed()))),
      )
    }
  }
}

// SPDX-License-Identifier: Apache-2.0

///|
// ONNX input x[2,2] -> demo.Leaky(x, alpha=0.25) -> y[2,2].
let model_bytes : Bytes = b"\x08\x09\x3a\x57\x0a\x24\x0a\x01\x78\x12\x01\x79\x22\x05\x4c\x65\x61\x6b\x79\x2a\x0f\x0a\x05\x61\x6c\x70\x68\x61\x15\x00\x00\x80\x3e\xa0\x01\x01\x3a\x04\x64\x65\x6d\x6f\x12\x05\x6c\x65\x61\x6b\x79\x5a\x13\x0a\x01\x78\x12\x0e\x0a\x0c\x08\x01\x12\x08\x0a\x02\x08\x02\x0a\x02\x08\x02\x62\x13\x0a\x01\x79\x12\x0e\x0a\x0c\x08\x01\x12\x08\x0a\x02\x08\x02\x0a\x02\x08\x02\x42\x04\x0a\x00\x10\x11\x42\x08\x0a\x04\x64\x65\x6d\x6f\x10\x01"

///|
fn leaky(
  node : @onnx.Node,
  inputs : ArrayView[@mtc.Tensor?],
) -> Array[@mtc.Tensor] raise @mtc.InputError {
  guard inputs is [Some(x)] && x.dtype == "float32" else {
    raise @mtc.InvalidInput("Leaky requires one float32 input")
  }
  let mut alpha = 0.01
  for a in node.attributes {
    if a.name == "alpha" && a.value is Number(v, ..) {
      alpha = v
    }
  }
  let data = ReadOnlyArray::makei(x.data.length(), i => {
    let value = x.data[i]
    if value >= 0 {
      value
    } else {
      Float::from_double(value * alpha).to_double()
    }
  })
  [{ ..x, data, }]
}

///|
fn evaluate() -> @mtc.Tensors raise @mtc.InputError {
  let references = @ref.registry()
  references.register("Leaky", leaky, domain="demo")
  let model = @onnx.parse(model_bytes)
  let runner = @ref.runner(model, references~)
  let feed = @mtc.from_tensors([
    { name: "x", shape: [2, 2], dtype: "float32", data: [-4, 2, 3, -2], },
  ])
  runner.with_session(active => active.infer(feed).outputs)
}

///|
fn main {
  println(
    @json.to_json(
      evaluate() catch {
        @mtc.InvalidInput(reason) => abort(reason)
      },
    ).stringify(),
  )
}

///|
test "the custom reference binds the graph output by name" {
  let result = evaluate()
  assert_true(result.get("y").unwrap().data == [-1.0, 2.0, 3.0, -0.5])
}

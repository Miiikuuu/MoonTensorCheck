// SPDX-License-Identifier: Apache-2.0

///|
fn batch(rows : Int32) -> @mtc.PackedTensor raise @mtc.InputError {
  @mtc.PackedTensor::from_tensor({
    name: "x",
    dtype: "float32",
    shape: [rows, 32],
    data: ReadOnlyArray::makei(rows * 32, i => (i % 29 - 13).to_double()),
  })
}

///|
/// Each replacement copies the input of a LeakyRelu stage. The original
/// two stages have slopes 1/4 and 1/8. Both outputs remain independently owned.
fn verify(
  outputs : Array[@mtc.PackedTensor],
  rows : Int32,
) -> Unit raise @mtc.InputError {
  guard outputs.length() == 2 else {
    raise @mtc.InvalidInput("expected h and y")
  }
  for output in outputs {
    guard output.shape == [rows, 32] && output.name is ("h" | "y") else {
      raise @mtc.InvalidInput("unexpected output \{output.name}")
    }
    let slope = if output.name == "h" { 0.25 } else { 0.03125 }
    for i, value in output.unpack().data {
      let x = (i % 29 - 13).to_double()
      let expected = if x < 0 { x * slope } else { x }
      guard value == expected else {
        raise @mtc.InvalidInput("incorrect \{output.name} at \{i}")
      }
    }
  }
}

///|
/// Run from the repository root after replacing the two Identity nodes.
async fn main {
  try {
    guard @env.args().contains("--allow-python") else {
      raise @mtc.InvalidInput(
        "review the sample plugin before using --allow-python",
      )
    }
    let settings = @trt.options(
      python_plugins=["examples/plugins/qdp/copy_plugin.py"],
      allow_python=true,
    )
    let profile = @trt.shape_range([4, 32], min=[1, 32], max=[8193, 32])
    let builder = @trt.config(profiles=[{ "x": profile }])
    let model = @fs.read_binary("target/qdp-demo/copy.onnx")
    let plan = @trt.build(Memory(model), settings~, builder~)
    let session = @trt.open_packed(Memory(plan.engine), settings~)
    defer session.close()
    let (first, _) = session.infer([batch(8193)])
    let (second, _) = session.infer([batch(1)])
    session.close()
    verify(first, 8193)
    verify(second, 1)
    println("Verified two outputs for 8193 rows and 1 row")
  } catch {
    error => {
      @stdio.stderr.text.write("error: \{error}\n")
      @env.exit(2)
    }
  }
}

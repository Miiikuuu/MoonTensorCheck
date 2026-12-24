// SPDX-License-Identifier: Apache-2.0

///|
/// Run a trusted bias-and-Relu plan from the layout example. Input and
/// output bytes remain logical float32 in [batch, channel, height, width]
/// order even when the engine binds HWC and CHW32 device buffers.
fn check(path : String) -> Json raise @mtc.InputError {
  let session = @engine.open_packed(File(path))
  defer session.close()
  let plane = 91 * 257
  for step, batch in [1, 3, 1] {
    let input : @mtc.Tensor = {
      name: "x",
      dtype: "float32",
      shape: [batch, 3, 91, 257],
      data: ReadOnlyArray::makei(batch * 3 * plane, i => {
        ((i + step * 3) % 31 - 15).to_double()
      }),
    }
    let (result, _) = session.infer([@mtc.PackedTensor::from_tensor(input)])
    guard result.length() == 1 else {
      raise @mtc.InvalidInput("expected one output")
    }
    let output = result[0].unpack()
    guard output.name == "y" && output.shape == input.shape else {
      raise @mtc.InvalidInput("unexpected layout example output")
    }
    for i, value in input.data {
      let bias = (i / plane % 3).to_double()
      guard output.data[i] == (value + bias).max(0.0) else {
        raise @mtc.InvalidInput(
          "batch \{batch}: incorrect output at index \{i}",
        )
      }
    }
  }
  session.memory_stats()
}

///|
async fn main {
  let result = try {
    guard @env.args()[1:] is [path] else {
      raise @mtc.InvalidInput("expected a trusted layout example engine")
    }
    check(path)
  } catch {
    @mtc.InvalidInput(reason) => {
      @stdio.stderr.text.write("error: \{reason}\n")
      @env.exit(2)
    }
  }
  println(result.stringify())
}

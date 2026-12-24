// SPDX-License-Identifier: Apache-2.0

///|
/// Capture the intermediate Relu from the generated example while the
/// engine still exports only the model's ordinary outputs, y and sum.
fn trace(path : String) -> Json raise @mtc.InputError {
  let settings = @engine.options(debug_tensor_limit=32)
  let session = @engine.open_packed(File(path), settings~)
  defer session.close()
  let captured = []
  let sizes = []
  for rows in [1, 4, 2] {
    let x : @mtc.Tensor = {
      name: "x",
      dtype: "float32",
      shape: [rows, 2],
      data: ReadOnlyArray::makei(2 * rows, i => (i + 1 - rows).to_double()),
    }
    let (ports, _) = session.infer([@mtc.PackedTensor::from_tensor(x)])
    guard ports.length() == 3 &&
      ports[0].name == "y" &&
      ports[1].name == "sum" &&
      ports[2].name == "positive" else {
      raise @mtc.InvalidInput("expected y, sum and the debug tensor positive")
    }
    captured.push(ports[2])
    guard session.memory_stats() is Object(stats) &&
      stats.get("debug_tensor_bytes") is Some(Number(bytes, ..)) &&
      bytes == (rows * 8).to_double() else {
      raise @mtc.InvalidInput("incorrect debug tensor size")
    }
    sizes.push(bytes)
  }
  // Earlier packed outputs must remain owned after resizing and closing.
  session.close()
  for i, rows in [1, 4, 2] {
    let tensor = captured[i].unpack()
    guard tensor.shape == [rows, 2] else {
      raise @mtc.InvalidInput("unexpected debug tensor shape")
    }
    for j, value in tensor.data {
      guard value == (j + 1 - rows).max(0).to_double() else {
        raise @mtc.InvalidInput("incorrect debug tensor at batch \{rows}")
      }
    }
  }
  {
    "name": "positive",
    "batches": [1, 4, 2],
    "debug_bytes": @json.to_json(sizes),
  }
}

///|
async fn main {
  let result = try {
    guard @env.args()[1:] is [engine] else {
      raise @mtc.InvalidInput("expected one trusted engine with a marked Relu")
    }
    trace(engine)
  } catch {
    @mtc.InvalidInput(reason) => {
      @stdio.stderr.text.write("error: \{reason}\n")
      @env.exit(2)
    }
  }
  println(result.stringify())
}

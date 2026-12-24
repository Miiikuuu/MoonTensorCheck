// SPDX-License-Identifier: Apache-2.0

///|
/// Run the generated two-projection plan at four batch sizes. Compare
/// required and reserved activation bytes after growing and shrinking.
fn trace(args : ArrayView[String]) -> Json raise @mtc.InputError {
  guard args.length() >= 2 else {
    raise @mtc.InvalidInput(
      "expected MODEL.engine static|profile|runtime [--allow-python PLUGIN.py]",
    )
  }
  let strategy : @engine.AllocationStrategy = match args[1] {
    "static" => Static
    "profile" => Profile
    "runtime" => Runtime
    _ => raise @mtc.InvalidInput("expected static, profile or runtime")
  }
  let plugins = match args[2:] {
    [] => []
    ["--allow-python", path] => [path]
    _ => raise @mtc.InvalidInput("unexpected plugin arguments")
  }
  let settings = @engine.options(
    allocation_strategy=strategy,
    weight_streaming_budget=Percent(50.0),
    python_plugins=plugins,
    allow_python=!plugins.is_empty(),
  )
  let session = @engine.open_packed(File(args[0]), settings~)
  defer session.close()
  let steps = []
  for rows in [1, 8, 64, 1] {
    let x : @mtc.Tensor = {
      name: "x",
      dtype: "float32",
      shape: [rows, 128],
      data: ReadOnlyArray::makei(rows * 128, _ => 1.0),
    }
    let (out, _) = session.infer([@mtc.PackedTensor::from_tensor(x)])
    guard out.length() == 1 else {
      raise @mtc.InvalidInput("expected one output")
    }
    let y = out[0].unpack()
    guard y.name == "y" && y.shape == x.shape && y.data == x.data else {
      raise @mtc.InvalidInput("incorrect output for batch \{rows}")
    }
    let entry : Json = {
      "batch": @json.to_json(rows),
      "activation_memory": session.memory_stats(),
    }
    steps.push(entry)
  }
  Json::array(steps)
}

///|
async fn main {
  let report = trace(@env.args()[1:]) catch {
    @mtc.InvalidInput(reason) => {
      @stdio.stderr.text.write("error: \{reason}\n")
      @env.exit(2)
    }
  }
  println(report.stringify())
}

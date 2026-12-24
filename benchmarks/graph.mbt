// SPDX-License-Identifier: Apache-2.0

///|
fn edit_model(data : Bytes, mode : String) -> Bytes raise @mtc.InputError {
  let graph = @onnx.parse(data)
  let result = if mode == "extract" {
    graph.extract(outputs=["mid"])
  } else if mode == "bounds" {
    graph.set_upper_bound({ "": 64L })
  } else {
    graph.prune()
  }
  result.serialize()
}

///|
async fn run_graph(
  path : String,
  target : String,
  mode : String,
  repeats : Int32,
) -> Unit {
  let data = @fs.read_binary(path)
  let samples = []
  for i in 0..<=repeats {
    let start = @bench.monotonic_clock_start()
    let result = edit_model(data, mode)
    let elapsed = @bench.monotonic_clock_end(start)
    if i > 0 {
      samples.push(elapsed / 1000.0)
    }
    if i == repeats {
      @fs.write_binary(target, result, create_mode=CreateNew)
    }
  }
  println(@json.to_json(samples).stringify())
}

// SPDX-License-Identifier: Apache-2.0

///|
priv enum GraphInference {
  Automatic
  Refresh
  Declared
  StaticOnnx
  Sampled(ShapeSample)
}

///|
fn graph_inference(
  infer : Bool?,
  onnx : Bool,
  sample : ShapeSample?,
) -> GraphInference raise @mtc.InputError {
  if onnx {
    guard infer != Some(false) && sample is None else {
      raise @mtc.InvalidInput(
        "--no-onnxruntime-shape-inference conflicts with disabled or sample-based shape inference",
      )
    }
    return StaticOnnx
  }
  if sample is Some(feed) {
    return Sampled(feed)
  }
  match infer {
    None => Automatic
    Some(true) => Refresh
    Some(false) => Declared
  }
}

///|
fn infer_graph(model : @onnx.Model) -> @onnx.Model raise @mtc.InputError {
  @onnxrt.infer_shapes(model, settings=@onnxrt.options(threads=1))
}

///|
// Use ONNX's file interface so that the Python worker never needs a second
// Python protobuf or an encoded copy of the weights in stdin or stdout.
// Only the already embedded model is handed to ONNX, with fresh paths.
let onnx_inference_script =
  #|import sys
  #|from onnx.shape_inference import infer_shapes_path
  #|infer_shapes_path(sys.argv[1], sys.argv[2])

///|
async fn infer_static_graph(graph : @onnx.Model) -> @onnx.Model {
  guard graph.external_ranges().is_empty() else {
    raise @mtc.InvalidInput("ONNX shape inference requires embedded weights")
  }
  let dir = @fs.tmpdir(prefix="mtc-infer")
  defer @fs.remove(dir, recursive=true, allow_missing=true)
  let source = dir + "/source.onnx"
  let dest = dir + "/inferred.onnx"
  @fs.write_binary(source, graph.serialize(), create_mode=CreateNew)
  let python = @env.get_env_var("MTC_PYTHON").unwrap_or("python")
  let result = @process.run(
    python,
    ["-I", "-B", "-c", onnx_inference_script, source, dest],
    stdin=Empty,
    stdout=Collect,
    stderr=Collect,
    cancel_handler=@process.hard_cancel(),
  )
  guard result.exit_code == 0 else {
    let detail = @utf8.decode_lossy(result.stderr_binary())
    raise @mtc.InvalidInput(
      "ONNX shape inference failed with \{python} (requires Python onnx): \{detail}",
    )
  }
  read_model(dest)
}

// SPDX-License-Identifier: Apache-2.0

///|
priv struct TfExportArgs {
  framework : FrameworkArgs
  opset : Int32
  optimize : Bool
  json : Bool
}

///|
// Only an explicit --tf can opt into loading a TensorFlow source. Reuse the
// regular graph edit and file options after resolving the public TF ports.
fn tf_export_args(
  args : ArrayView[String],
) -> (TfExportArgs, Array[String]) raise @mtc.InputError {
  let framework = FrameworkArgs::new()
  let mut opset = None
  let mut optimize = true
  let mut json = false
  let rest = []
  for i = 0; i < args.length(); i = i + 1 {
    let next = framework.consume(args, i)
    if next != i {
      continue next
    }
    match args[i] {
      "--opset" => {
        let value = integer_option(args, i, opset)
        guard value > 0 else {
          raise @mtc.InvalidInput("expected a positive ONNX opset")
        }
        opset = Some(value)
        continue i + 2
      }
      "--no-tf2onnx-optimize" if optimize => optimize = false
      "--json" => {
        guard !json else { raise @mtc.InvalidInput("duplicate --json") }
        json = true
      }
      arg => rest.push(arg)
    }
  }
  let selected = []
  framework.append(selected)
  guard selected[:] is [model] && model.kind is Tf else {
    raise @mtc.InvalidInput("convert expects one --tf source")
  }
  for key in ["--save-timeline", "--save-pb", "--save-tensorboard"] {
    guard !framework.options.contains(key) else {
      raise @mtc.InvalidInput("\{key} is unavailable during ONNX conversion")
    }
  }
  rest.insert(0, model.path)
  ({ framework, opset: opset.unwrap_or(11), optimize, json, }, rest)
}

///|
// Return only the decoded ONNX model. The TensorFlow worker has already
// exited by the time a TensorRT builder or ONNX Runtime session starts.
async fn TfExportArgs::export_model(
  self : TfExportArgs,
  path : String,
  target : String,
  directory? : String,
) -> @onnx.Model {
  guard directory is None else {
    raise @mtc.InvalidInput("external ONNX input data requires an ONNX source")
  }
  guard !target.is_blank() && !@fs.exists(target) else {
    raise @mtc.InvalidInput("output already exists or is blank: \{target}")
  }
  let settings = self.framework.tensorflow(path)
  @tf.to_onnx(settings, opset=self.opset, optimize=self.optimize)
}

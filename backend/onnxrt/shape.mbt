// SPDX-License-Identifier: Apache-2.0

///|
/// Let ONNX Runtime resolve the output metadata of every top-level node.
/// The temporary graph exposes intermediate values as graph outputs. This
/// loads an in-memory model and does not read external weight files.
pub fn infer_shapes(
  model : @onnx.Model,
  settings? : Options,
) -> @onnx.Model raise @mtc.InputError {
  let outputs = model.layer_outputs()
  if outputs.is_empty() {
    return model
  }
  let probe = model.shape_probe(outputs~)
  let info = inspect(Memory(probe.serialize()), settings?)
  model.annotate(info.outputs[:])
}

///|
/// Specialize a graph to a single sample. By default all top-level layer
/// outputs are probed. Supply a list of cut points to limit live outputs.
/// Only types and shapes cross the output FFI boundary. The runtime still
/// holds each requested tensor for the duration of the call.
pub fn fallback_inference(
  model : @onnx.Model,
  feed : @mtc.Tensors,
  outputs? : Array[String],
  settings? : Options,
) -> @onnx.Model raise @mtc.InputError {
  let names = outputs.unwrap_or_else(() => model.layer_outputs())
  let specs = @mtc.from_feed_dict(feed).inputs[:].to_owned()
  if names.is_empty() {
    @mtc.check_inputs(model.input_metadata(), feed)
    return model.annotate(specs)
  }
  let probe = model.shape_probe(outputs=names)
  let config = if settings is Some(x) { x } else { options() }
  let handle = open_model(Memory(probe.serialize()), config)
  defer handle.close()
  let info = handle.info()
  @mtc.check_inputs(@mtc.metadata(info.inputs[:]), feed)
  handle.bind_feed(info, feed)
  ignore(handle.execute())
  for i, output in info.outputs {
    let (dtype, shape) = handle.output_info(i, output)
    if feed.get(output.name) is None {
      let dims : ReadOnlyArray[@mtc.Dimension] = shape.map(n => Fixed(n))
      specs.push(@mtc.spec(output.name, dtype.name(), dims[:]))
    }
  }
  model.annotate(specs)
}

///|
/// Evaluate constant regions in one session by default. Partitioned folding
/// closes each probe session before opening the next one. The portable
/// ONNX package determines which operators can be folded.
pub fn fold_constants(
  model : @onnx.Model,
  settings? : Options,
  fold_shapes? : Bool,
  size_threshold? : Int32,
  partitioning? : @onnx.FoldPartitioning,
  on_failure? : (ReadOnlyArray[String], String) -> Unit,
) -> @onnx.Model raise @mtc.InputError {
  // Provider setup must not be mistaken for a local operator failure.
  if partitioning is Some(_) {
    ignore(runtime(settings?, verify=true))
  }
  model.fold_constants(
    probe => {
      let session = open_packed(Memory(probe.serialize()), settings?)
      defer session.close()
      let (results, _) = session.infer([])
      results
    },
    fold_shapes?,
    size_threshold?,
    partitioning?,
    on_failure?,
  )
}

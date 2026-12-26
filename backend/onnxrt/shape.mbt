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
  let probe = model.shape_probe()
  let info = inspect(Memory(probe.serialize()), settings?)
  model.annotate(info.outputs[:])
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

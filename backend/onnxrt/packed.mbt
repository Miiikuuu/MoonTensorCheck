// SPDX-License-Identifier: Apache-2.0

///|
/// A session for callers that already own packed CPU buffers. Inputs are
/// borrowed for the duration of each call. Outputs own independent bytes.
struct PackedSession {
  handle : Handle
  model : ModelInfo
  inputs : @mtc.TensorMetadata
  mut closed : Bool
}

///|
/// Open a packed session. Use defer session.close() to release it promptly.
pub fn open_packed(
  model : Model,
  settings? : Options,
) -> PackedSession raise @mtc.InputError {
  let config = if settings is Some(x) { x } else { options() }
  let handle = open_model(model, config)
  errdefer handle.close()
  let model = handle.info()
  let inputs = @mtc.metadata(model.inputs[:])
  { handle, model, inputs, closed: false, }
}

///|
/// Return a snapshot of the loaded model's tensor contracts.
pub fn PackedSession::info(self : PackedSession) -> ModelInfo {
  self.model
}

///|
/// Release the session. Earlier output buffers remain valid.
pub fn PackedSession::close(self : PackedSession) -> Unit {
  if !self.closed {
    self.closed = true
    self.handle.close()
  }
}

///|
/// Execute one packed feed and return the ordered outputs and runtime in
/// seconds. No intermediate Double representation is required.
pub fn PackedSession::infer(
  self : PackedSession,
  feed : ArrayView[@mtc.PackedTensor],
) -> (Array[@mtc.PackedTensor], Double) raise @mtc.InputError {
  guard !self.closed else {
    raise @mtc.InvalidInput("packed session is closed")
  }
  let handle = self.handle
  defer handle.reset()
  let inputs = @mtc.check_packed_inputs(self.inputs, feed)
  for i, x in inputs {
    let shape = FixedArray::makei(x.shape.length(), j => x.shape[j].to_int64())
    if handle.bind(i, x.dtype.onnx(), shape, x.data) == 0 {
      handle.check()
      raise @mtc.InvalidInput("failed to bind \{x.name}")
    }
  }
  let seconds = handle.execute()
  let results = []
  for i, output in self.model.outputs {
    let (dtype, shape) = handle.output_info(i, output)
    let data = handle.output(i)
    handle.check()
    results.push(@mtc.PackedTensor::new(data, name=output.name, dtype~, shape~))
  }
  (results, seconds)
}

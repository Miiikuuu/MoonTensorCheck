// SPDX-License-Identifier: Apache-2.0

///|
/// A reusable, synchronous OM session. Device allocations are reused across
/// inferences. Output bytes outlive the session and later executions.
struct PackedSession {
  handle : Handle
  model : ModelInfo
  inputs : @mtc.TensorMetadata
  mut closed : Bool
}

///|
fn activate(
  path : Bytes,
  settings : Options,
) -> PackedSession raise @mtc.InputError {
  let (handle, model) = load(path, settings)
  errdefer handle.close()
  let inputs = model.input_metadata()
  { handle, model, inputs, closed: false, }
}

///|
/// Open a packed OM session. Use defer session.close() after opening.
pub fn open_packed(
  path : String,
  settings? : Options,
) -> PackedSession raise @mtc.InputError {
  let config = if settings is Some(x) { x } else { options() }
  activate(model_path(path), config)
}

///|
/// Return the model's I/O metadata, including capacities and batch sizes.
pub fn PackedSession::info(self : PackedSession) -> ModelInfo {
  self.model
}

///|
/// Release model, device buffers and context. Safe to call more than once.
pub fn PackedSession::close(self : PackedSession) -> Unit {
  if !self.closed {
    self.closed = true
    self.handle.close()
  }
}

///|
fn PackedSession::execute(
  self : PackedSession,
  feed : FixedArray[Bytes],
  batch : Int32,
) -> (Array[@mtc.PackedTensor], Double) raise @mtc.InputError {
  let data = self.handle.infer(feed, batch)
  self.handle.check()
  let results = []
  for i, output in self.model.outputs {
    let dtype = @mtc.DataType::parse(output.dtype).unwrap()
    let shape = if batch == 0 {
      output.shape
    } else {
      let dims = self.handle.current_shape(i)
      self.handle.check()
      ReadOnlyArray::makei(dims.length(), j => dims[j])
    }
    results.push(
      @mtc.PackedTensor::new(data[i], name=output.name, dtype~, shape~),
    )
  }
  (results, self.handle.seconds())
}

///|
/// Run one named, dense, little-endian feed. The duration in seconds covers
/// only synchronous aclmdlExecute, excluding host transfers and conversion.
pub fn PackedSession::infer(
  self : PackedSession,
  feed : ArrayView[@mtc.PackedTensor],
) -> (Array[@mtc.PackedTensor], Double) raise @mtc.InputError {
  guard !self.closed else {
    raise @mtc.InvalidInput("Ascend session is closed")
  }
  let ordered = @mtc.check_packed_inputs(self.inputs, feed)
  let batch = self.model.batch(i => ordered[i].shape[0])
  self.execute(FixedArray::makei(ordered.length(), i => ordered[i].data), batch)
}

///|
fn PackedSession::evaluate(
  self : PackedSession,
  feed : @mtc.Tensors,
) -> @mtc.IterationResult raise @mtc.InputError {
  // The base runner has checked names, dtypes and shapes already.
  let inputs = self.model.inputs
  let batch = self.model.batch(i => feed.get(inputs[i].name).unwrap().shape[0])
  let buffers = FixedArray::makei(inputs.length(), i => {
    @mtc.tensor_bytes(feed.get(inputs[i].name).unwrap())
  })
  let (packed, seconds) = self.execute(buffers, batch)
  let outputs = @mtc.from_tensors(packed.map(x => x.unpack()))
  { outputs, runtime: Some(seconds), }
}

///|
/// Create a lazy AscendCL runner. Use a trusted .om for the target
/// SoC. Activation fails if the runtime, device or contracts are unavailable.
pub fn runner(
  path : String,
  name~ : String = "ascend",
  settings? : Options,
) -> @base.Runner raise @mtc.InputError {
  let config = if settings is Some(x) { x } else { options() }
  let file = model_path(path)
  @base.Runner::new(name, () => {
    let session = activate(file, config)
    @base.Session::{
      inputs: session.inputs,
      infer: feed => session.evaluate(feed),
      close: () => session.close(),
    }
  })
}

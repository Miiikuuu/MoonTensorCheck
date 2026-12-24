// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/trt/runner.py. One context per session,
// reusable pinned and device buffers, independent CPU outputs.

///|
/// TensorRT execution with packed CPU tensors and a selected profile.
struct PackedSession {
  handle : Connection
  inputs : @mtc.TensorMetadata
  outputs : ReadOnlyArray[@mtc.TensorSpec]
  capture : Bool
  mut closed : Bool
}

///|
/// Load a trusted engine and allocate a context. Release with close().
pub fn open_packed(
  engine : Source,
  settings? : Options,
) -> PackedSession raise @mtc.InputError {
  let handle = acquire("load", Some(engine), settings)
  errdefer handle.close()
  let info = handle.json()
  verify_memory_options(info, settings)
  guard info is Object(fields) && fields.get("outputs") is Some(raw) else {
    raise @mtc.InvalidInput("malformed TensorRT engine description")
  }
  let inputs = @mtc.parse_metadata(info.stringify())
  let entries : Json = { "inputs": raw }
  let outputs = @mtc.parse_metadata(entries.stringify()).inputs
  {
    handle,
    inputs,
    outputs,
    capture: capture_enabled(info, settings),
    closed: false,
  }
}

///|
/// The contract for the selected optimization profile.
pub fn PackedSession::input_metadata(
  self : PackedSession,
) -> @mtc.TensorMetadata {
  self.inputs
}

///|
/// Close the context and release device memory. Earlier outputs stay valid.
pub fn PackedSession::close(self : PackedSession) -> Unit {
  if !self.closed {
    self.closed = true
    self.handle.close()
  }
}

///|
/// Infer one feed. Time includes device transfers and stream synchronization.
/// Each output owns its data after the next inference or session close.
pub fn PackedSession::infer(
  self : PackedSession,
  feed : ArrayView[@mtc.PackedTensor],
) -> (Array[@mtc.PackedTensor], Double) raise @mtc.InputError {
  guard !self.closed else {
    raise @mtc.InvalidInput("TensorRT session is closed")
  }
  let handle = match self.handle {
    Worker(session) => return session.packed().infer(feed)
    Native(raw) => raw
  }
  let ordered = @mtc.check_packed_inputs(self.inputs, feed)
  let start = @bench.monotonic_clock_start()
  for i, input in ordered {
    let dims = FixedArray::makei(input.shape.length(), j => input.shape[j])
    handle.bind(i, dims, input.data)
    handle.check()
  }
  handle.run()
  handle.check()
  let results = []
  for i, output in self.result_ports(handle) {
    guard @mtc.DataType::parse(output.dtype) is Some(dtype) else {
      raise @mtc.InvalidInput("unsupported output dtype: \{output.dtype}")
    }
    let shape = handle.shape(i)
    let data = handle.bytes(3, index=i)
    results.push(@mtc.PackedTensor::new(data, name=output.name, dtype~, shape~))
  }
  (results, @bench.monotonic_clock_end(start) / 1000000.0)
}

///|
fn PackedSession::evaluate(
  self : PackedSession,
  feed : @mtc.Tensors,
) -> @mtc.IterationResult raise @mtc.InputError {
  let handle = match self.handle {
    Worker(session) => return session.infer(feed)
    Native(raw) => raw
  }
  let start = @bench.monotonic_clock_start()
  // BaseRunner has already validated every input name, dtype and shape.
  for i, input in self.inputs.inputs {
    let tensor = feed.get(input.name).unwrap()
    let dims = FixedArray::makei(tensor.shape.length(), j => tensor.shape[j])
    if input.dtype == "float32" {
      handle.bind_f32(i, dims, tensor.data)
    } else {
      handle.bind(i, dims, @mtc.tensor_bytes(tensor))
    }
    handle.check()
  }
  handle.run()
  handle.check()
  let outputs : Array[@mtc.Tensor] = []
  for i, output in self.result_ports(handle) {
    let shape = handle.shape(i)
    if output.dtype == "float32" {
      let data = handle.output_f32(i)
      handle.check()
      outputs.push({ name: output.name, dtype: output.dtype, shape, data, })
    } else {
      let data = handle.bytes(3, index=i)
      let dtype = @mtc.DataType::parse(output.dtype).unwrap()
      outputs.push(
        @mtc.tensor_from_bytes(data, name=output.name, dtype~, shape~),
      )
    }
  }
  let elapsed = @bench.monotonic_clock_end(start) / 1000000.0
  { outputs: @mtc.from_tensors(outputs), runtime: Some(elapsed), }
}

///|
/// Create a lazy TensorRT runner. Only activation loads the native module.
pub fn runner(
  engine : Source,
  name~ : String = "trt",
  settings? : Options,
) -> @base.Runner raise @mtc.InputError {
  @base.Runner::new(name, () => {
    let session = open_packed(engine, settings?)
    @base.Session::{
      inputs: session.input_metadata(),
      infer: feed => session.evaluate(feed),
      close: () => session.close(),
    }
  })
}

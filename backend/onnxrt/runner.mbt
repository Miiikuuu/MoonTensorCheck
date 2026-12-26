// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/onnxrt/runner.py. Measure only the runtime
// call. Materialize independent output tensors before releasing OrtValues.

///|
fn Handle::execute(self : Handle) -> Double raise @mtc.InputError {
  let start = @bench.monotonic_clock_start()
  let status = self.run()
  let seconds = @bench.monotonic_clock_end(start) / 1000000.0
  if status == 0 {
    self.check()
    raise @mtc.InvalidInput("ONNX Runtime inference failed")
  }
  seconds
}

///|
fn Handle::output_info(
  self : Handle,
  i : Int32,
  output : @mtc.TensorSpec,
) -> (@mtc.DataType, ReadOnlyArray[Int32]) raise @mtc.InputError {
  let code = self.describe(2, i)
  self.check()
  guard @mtc.DataType::from_onnx(code) is Some(dtype) &&
    dtype.name() == output.dtype else {
    raise @mtc.InvalidInput("\{output.name}: unexpected output type \{code}")
  }
  let shape = ReadOnlyArray::makei(self.rank(), j => self.dim(j))
  (dtype, shape)
}

///|
// Callers validate names, shapes and types and own reset/close on failure.
fn Handle::bind_feed(
  self : Handle,
  info : ModelInfo,
  feed : @mtc.Tensors,
) -> Unit raise @mtc.InputError {
  for i, input in info.inputs {
    let tensor = feed.get(input.name).unwrap()
    let dtype = @mtc.DataType::parse(input.dtype).unwrap()
    let shape = FixedArray::makei(tensor.shape.length(), j => {
      tensor.shape[j].to_int64()
    })
    let success = match dtype {
      F32 | F64 => self.bind_floats(i, dtype.onnx(), shape, tensor.data)
      _ => self.bind(i, dtype.onnx(), shape, @mtc.tensor_bytes(tensor))
    }
    if success == 0 {
      self.check()
      raise @mtc.InvalidInput("failed to bind \{input.name}")
    }
  }
}

///|
fn Handle::evaluate(
  self : Handle,
  info : ModelInfo,
  feed : @mtc.Tensors,
) -> @mtc.IterationResult raise @mtc.InputError {
  defer self.reset()
  self.bind_feed(info, feed)
  let seconds = self.execute()
  let outputs : Array[@mtc.Tensor] = []
  for i, output in info.outputs {
    let (dtype, shape) = self.output_info(i, output)
    match dtype {
      F32 | F64 => {
        let data = self.output_floats(i, dtype.onnx())
        self.check()
        outputs.push({ name: output.name, shape, dtype: output.dtype, data, })
      }
      _ => {
        let bytes = self.output(i)
        self.check()
        outputs.push(
          @mtc.tensor_from_bytes(bytes, name=output.name, shape~, dtype~),
        )
      }
    }
  }
  { outputs: @mtc.from_tensors(outputs), runtime: Some(seconds), }
}

///|
/// Make a lazy ONNX Runtime runner. Activation creates a session and checks
/// dense numeric input and output metadata. No runtime is loaded at import.
pub fn runner(
  model : Model,
  name~ : String = "onnxrt",
  settings? : Options,
) -> @base.Runner raise @mtc.InputError {
  let config = if settings is Some(x) { x } else { options() }
  @base.Runner::new(name, () => {
    let handle = open_model(model, config)
    errdefer handle.close()
    let info = handle.info()
    let inputs = @mtc.metadata(info.inputs[:])
    @base.Session::{
      inputs,
      infer: feed => handle.evaluate(info, feed),
      close: () => handle.close(),
    }
  })
}

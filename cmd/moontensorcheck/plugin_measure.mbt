// SPDX-License-Identifier: Apache-2.0

///|
priv struct Measurement {
  outputs : Array[@mtc.Tensors]
  latency_ms : Double
}

///|
fn TuneArgs::verify_sample(
  self : TuneArgs,
  i : Int32,
  result : @mtc.Tensors,
  reference : @mtc.Tensors?,
) -> Unit raise @mtc.InputError {
  let validation = @mtc.validate(result, check_inf=true)
  guard validation.passed else {
    raise @mtc.InvalidInput(
      "non-finite output \{validation.first_failure.unwrap_or("")} on sample \{i}",
    )
  }
  if reference is Some(expected) {
    let verdict = @mtc.compare(expected, result, atol=self.atol, rtol=self.rtol)
    guard verdict.passed else {
      raise @mtc.InvalidInput(
        "output mismatch on sample \{i}: \{verdict.first_failure.unwrap_or("")}",
      )
    }
    for t in expected.tensors() {
      guard result.get(t.name) is Some(value) && value.dtype == t.dtype else {
        raise @mtc.InvalidInput("missing output or dtype mismatch: \{t.name}")
      }
    }
  }
}

///|
// Share the exact same feeds with every trial. Validate all samples
// before collecting runtime metadata. Build and validation stay untimed.
fn TuneArgs::measure(
  self : TuneArgs,
  runner : @base.Runner,
  feeds : Array[@mtc.Tensors],
  reference : Measurement?,
) -> Measurement raise @mtc.InputError {
  runner.with_session(active => {
    let outputs = []
    for i, feed in feeds {
      let result = active.infer(feed).outputs
      self.verify_sample(
        i,
        result,
        reference.map(previous => previous.outputs[i]),
      )
      if reference is None {
        outputs.push(result)
      }
    }
    for i in 0..<self.warm {
      ignore(active.infer(feeds[i % feeds.length()]))
    }
    let measurements = []
    for _ in 0..<self.repeats {
      let mut seconds = 0.0
      for feed in feeds {
        seconds += active.infer(feed).runtime.unwrap()
      }
      measurements.push(seconds * 1000.0 / feeds.length().to_double())
    }
    // Stateful or unstable candidates must still pass after timing.
    let reference = if reference is Some(saved) {
      saved.outputs
    } else {
      outputs
    }
    for i, feed in feeds {
      self.verify_sample(i, active.infer(feed).outputs, Some(reference[i]))
    }
    measurements.sort()
    let mid = measurements.length() / 2
    let latency_ms = if measurements.length() % 2 == 1 {
      measurements[mid]
    } else {
      (measurements[mid - 1] + measurements[mid]) * 0.5
    }
    Measurement::{ outputs, latency_ms, }
  })
}

///|
async fn TuneArgs::samples(
  self : TuneArgs,
  model : @onnx.Model,
) -> Array[@mtc.Tensors] {
  let metadata = model.input_metadata()
  let inputs = []
  if self.load_inputs.is_empty() {
    let generator = self.generation.loader(metadata)
    for i in 0..<generator.length() {
      inputs.push(generator.sample(i))
    }
  } else {
    let cache = load_inputs(self.load_inputs)
    for i in 0..<cache.length() {
      inputs.push(cache.sample(i, metadata~))
    }
  }
  guard !inputs.is_empty() else {
    raise @mtc.InvalidInput("expected at least one sample for tuning")
  }
  inputs
}

///|
priv struct TrialContext {
  args : TuneArgs
  feeds : Array[@mtc.Tensors]
  workspace : String
  mut timing : Bytes?
}

///|
async fn TrialContext::runner(
  self : TrialContext,
  model : @onnx.Model,
) -> @base.Runner {
  let args = self.args
  if args.cpu {
    let opts = args.settings
    if opts.threads is None {
      opts.threads = Some(1)
    }
    return @onnxrt.runner(Memory(model.serialize()), settings=opts.options())
  }
  let trt = args.trt
  let settings = trt.settings(args.settings.device)
  let source = @trt.Source::Memory(model.serialize())
  let calibration = trt.calibrator(
    source,
    settings,
    args.generation,
    args.load_inputs,
  )
  let sample = args.generation.shapes.copy()
  if trt.shapes.is_empty() {
    for t in self.feeds[0].tensors() {
      sample[t.name] = t.shape
    }
  }
  if args.reuse {
    let cache = self.workspace + "/timing.cache"
    trt.values["--save-timing-cache"] = cache
    if self.timing is Some(data) {
      @fs.write_binary(cache, data)
      trt.values["--load-timing-cache"] = cache
    }
  }
  let result = @trt.build(
    source,
    settings~,
    builder=trt.builder(None, sample, calibration?),
  )
  if result.timing_cache is Some(bytes) {
    self.timing = Some(bytes)
  }
  @trt.runner(Memory(result.engine), settings~)
}

// SPDX-License-Identifier: Apache-2.0

///|
fn require_calibration_options(
  trt : TrtArgs,
  generation : Generation,
  inputs : ArrayView[String],
  input_script? : InputScript,
) -> Unit raise @mtc.InputError {
  let generate = { ..generation, shapes: {}, }
  guard input_script is None ||
    (
      inputs.is_empty() &&
      generate.is_empty() &&
      !trt.values.contains("--calibration-data") &&
      trt.flags.contains("--int8")
    ) else {
    raise @mtc.InvalidInput(
      "a calibration script needs --int8 and no other input source",
    )
  }
  guard trt.flags.contains("--int8") ||
    (inputs.is_empty() && generate.is_empty()) else {
    raise @mtc.InvalidInput(
      "input generation and --load-inputs require --int8 when building",
    )
  }
  guard inputs.is_empty() ||
    (generate.is_empty() && !trt.values.contains("--calibration-data")) else {
    raise @mtc.InvalidInput("choose one calibration input source")
  }
  guard generate.is_empty() || !trt.values.contains("--calibration-data") else {
    raise @mtc.InvalidInput(
      "cannot generate and load calibration data together",
    )
  }
}

///|
fn TrtArgs::calibration_number(
  self : TrtArgs,
  key : String,
) -> Double? raise @mtc.InputError {
  if self.values.get(key) is Some(value) {
    Some(finite_value(value))
  } else {
    None
  }
}

///|
async fn TrtArgs::calibrator(
  self : TrtArgs,
  source : @trt.Source,
  settings : @trt.Options,
  generation : Generation,
  inputs : ArrayView[String],
  input_script? : InputScript,
) -> @trt.Calibration? {
  let explicit = input_script is Some(_) ||
    [
      "--calibration-data", "--calibration-cache", "--calibration-base-class", "--quantile",
      "--regression-cutoff",
    ].any(key => self.values.contains(key))
  if !self.flags.contains("--int8") {
    guard !explicit else {
      raise @mtc.InvalidInput("calibration requires --int8")
    }
    return None
  }
  let graph = @onnx.parse(
    match source {
      File(path) => @fs.read_binary(path)
      Memory(data) => data
    },
  )
  if graph.info().nodes.any(node => {
      node.op is ("QuantizeLinear" | "DequantizeLinear")
    }) {
    guard !explicit else {
      raise @mtc.InvalidInput("explicit Q/DQ models do not use calibration")
    }
    return None
  }
  let algorithm = self.values
    .get("--calibration-base-class")
    .unwrap_or("IInt8EntropyCalibrator2")
  let quantile = self.calibration_number("--quantile")
  let regression_cutoff = self.calibration_number("--regression-cutoff")
  if self.values.get("--calibration-cache") is Some(path) && @fs.exists(path) {
    guard @fs.kind(path) is Regular &&
      input_script is None &&
      !self.values.contains("--calibration-data") else {
      raise @mtc.InvalidInput(
        "an existing calibration cache must be a file and replaces calibration data",
      )
    }
    return Some(
      @trt.calibration(
        cache=@fs.read_binary(path),
        algorithm~,
        quantile?,
        regression_cutoff?,
      ),
    )
  }
  let feed = @trt.CalibrationFeed::new()
  let paths = if self.values.get("--calibration-data") is Some(path) {
    [path]
  } else {
    inputs.to_owned()
  }
  if input_script is Some(spec) {
    let source = spec.open()
    defer source.close()
    while source.next() is Some(row) {
      feed.push(row)
    }
  } else if paths.is_empty() {
    let metadata = graph.input_metadata()
    let profiles = self.profiles(generation.shapes)
    let shapes = Map([])
    let constants = generation.constants.copy()
    let shape_inputs = Map([])
    if !profiles.is_empty() {
      if metadata.inputs.any(input => input.dtype is ("int32" | "int64")) {
        guard self.parsed_network(source, settings) is Object(info) &&
          info.get("shape_inputs") is Some(Array(names)) else {
          raise @mtc.InvalidInput("missing calibration shape metadata")
        }
        for name in names {
          if name is String(value) {
            shape_inputs[value] = true
          }
        }
      }
      for name, bounds in profiles[profiles.length() - 1] {
        if shape_inputs.contains(name) {
          if !constants.contains(name) {
            constants[name] = ReadOnlyArray::makei(bounds.opt.length(), i => {
              bounds.opt[i].to_double()
            })
          }
        } else {
          shapes[name] = bounds.opt
        }
      }
    }
    let specs = []
    for input in metadata.inputs {
      let dtype = match input.dtype {
        "int32" | "int64" | "bool" => input.dtype
        _ => "float32"
      }
      specs.push({ ..input, dtype, })
    }
    let plan = { ..generation, shapes, constants, }
    let loader = plan.loader(@mtc.metadata(specs))
    @stdio.stderr.text.write(
      "Generating calibration data. Use representative --calibration-data for accuracy measurements.\n",
    )
    for i in 0..<loader.length() {
      feed.push(loader.sample(i))
    }
  } else {
    let data = input_replay(paths)
    defer data.close()
    while data.more() {
      feed.push(data.next())
    }
  }
  Some(@trt.calibration(feed~, algorithm~, quantile?, regression_cutoff?))
}

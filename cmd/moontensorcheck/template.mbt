// SPDX-License-Identifier: Apache-2.0

///|
let template_usage =
  #|Usage: moontensorcheck template onnx-gs MODEL.onnx -o FILE.py
  #|         [--shape-inference] [--fold-constants] [--cleanup] [--save-model PATH]
  #|       moontensorcheck template shard-hints MODEL.onnx -o HINTS.json [options]
  #|       moontensorcheck template trt-network [MODEL.onnx] -o FILE.py
  #|         [--strongly-typed] [--plugins LIB...] [--onnx-flags NAME...] [--plugin-instancenorm]
  #|       moontensorcheck template trt-config -o FILE.py [builder options]
  #|         [--input-shapes NAME:[D,...]...] [--int8 --calibration-cache CACHE]
  #|  The scripts use ONNX GraphSurgeon or TensorRT directly.
  #|  Paths in the scripts are relative to their working directory.
  #|  Generating a script never executes it or loads plugins.

///|
fn render_template(
  kind : String,
  args : ArrayView[String],
) -> (String, String) raise @mtc.InputError {
  let trt = TrtArgs::new()
  let sample = Map([])
  let flags = Map([])
  let mut out = None
  let mut source = None
  let mut target = None
  for i = 0; i < args.length(); i = i + 1 {
    if kind == "trt-config" ||
      (
        kind == "trt-network" &&
        args[i]
        is ("--plugins"
        | "--strongly-typed"
        | "--onnx-flags"
        | "--plugin-instancenorm")
      ) {
      let next = trt.consume(args, i)
      if next != i {
        continue next
      }
    }
    match args[i] {
      "-o" | "--output" if out is None &&
        i + 1 < args.length() &&
        !args[i + 1].has_prefix("-") &&
        !args[i + 1].is_blank() => {
        out = Some(args[i + 1])
        continue i + 2
      }
      "--shape-inference" | "--cleanup" | "--fold-constants" if kind ==
        "onnx-gs" => flags[args[i]] = true
      "--save-model" if kind == "onnx-gs" &&
        target is None &&
        i + 1 < args.length() &&
        !args[i + 1].has_prefix("-") => {
        target = Some(args[i + 1])
        continue i + 2
      }
      "--input-shapes" if kind == "trt-config" => {
        let end = list_end(args, i + 1)
        named_shapes(args[i + 1:end], sample)
        continue end
      }
      file if kind != "trt-config" && !file.has_prefix("-") && source is None =>
        source = Some(file)
      arg =>
        raise @mtc.InvalidInput("unexpected \{kind} template argument: \{arg}")
    }
  }
  guard out is Some(path) && source != out && target != out else {
    raise @mtc.InvalidInput("supply -o and a distinct script path")
  }
  let script = match kind {
    "onnx-gs" if source is Some(file) =>
      @template.onnx_gs(
        file,
        destination?=target,
        cleanup=flags.contains("--cleanup"),
        fold_constants=flags.contains("--fold-constants"),
        infer_shapes=flags.contains("--shape-inference"),
      )
    "trt-network" =>
      @template.trt_network(
        source?,
        plugins=trt.plugins,
        parser?=trt.parser(),
        strongly_typed=trt.flags.contains("--strongly-typed"),
      )
    "trt-config" => {
      for
        key in [
          "--optimization-profile", "--load-tactics", "--save-tactics", "--save-timing-cache",
          "--save-engine", "--calibration-base-class", "--quantile", "--regression-cutoff",
          "--calibration-data", "--allocation-strategy", "--weight-streaming-budget",
          "--debug-tensor-limit",
        ] {
        guard !trt.values.contains(key) else {
          raise @mtc.InvalidInput(
            "unsupported trt-config template option: \{key}",
          )
        }
      }
      guard trt.plugins.is_empty() &&
        trt.python_plugins.is_empty() &&
        trt.onnx_flags is None &&
        !trt.flags.contains("--plugin-instancenorm") &&
        (
          !trt.flags.contains("--strongly-typed") ||
          trt.flags.contains("--weight-streaming")
        ) &&
        trt.flags
        .keys()
        .all(key => !(key is ("--trt" | "--allow-host-code" | "--allow-python"))) else {
        raise @mtc.InvalidInput(
          "network and runtime options cannot configure a builder",
        )
      }
      @template.trt_config(
        trt.builder(None, sample),
        calibration_cache?=trt.values.get("--calibration-cache"),
      )
    }
    _ => raise @mtc.InvalidInput(template_usage)
  }
  (path, script)
}

///|
async fn template_command(args : ArrayView[String]) -> Int32 {
  if args.is_empty() || args.contains("--help") || args.contains("-h") {
    println(template_usage)
    return 0
  }
  let (path, script) = render_template(args[0], args[1:])
  @fs.write_text(path, script, create_mode=CreateNew)
  println("saved \{path}")
  0
}

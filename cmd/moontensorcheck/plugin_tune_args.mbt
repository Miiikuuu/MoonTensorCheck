// SPDX-License-Identifier: Apache-2.0

///|
priv struct TuneArgs {
  options : PluginOptions
  generation : Generation
  load_inputs : Array[String]
  trt : TrtArgs
  settings : BackendOptions
  cpu : Bool
  skip : Bool
  mode : String
  budget : Int32
  threshold : Double
  warm : Int32
  repeats : Int32
  atol : Double
  rtol : Double
  report : String?
  save : String?
  cache : String?
  reuse : Bool
}

///|
fn parse_tuning(raw : ArrayView[String]) -> TuneArgs raise @mtc.InputError {
  let args = raw.to_owned()
  let values = Map([])
  let counts = Map([])
  let numbers = Map([])
  let flags = Map([])
  let rest = []
  let inputs = []
  let trt = TrtArgs::new()
  let backend = BackendOptions::new()
  let generation = Generation::new()
  let mut cpu = false
  for i = 0; i < args.length(); i = i + 1 {
    if args[i] == "--allow-python" {
      guard !flags.contains(args[i]) else {
        raise @mtc.InvalidInput("duplicate --allow-python")
      }
      flags[args[i]] = true
      continue
    }
    if args[i] == "--plugin-libraries" {
      args[i] = "--plugins"
    }
    if args[i] == "--load-config-yaml" {
      args[i] = "--config"
    }
    let next = trt.consume(args, i)
    if next != i {
      continue next
    }
    let next = generation.consume(args, i)
    if next != i {
      continue next
    }
    let next = backend.consume(args, i)
    if next != i {
      if args[i] == "--onnxrt" {
        cpu = true
      }
      continue next
    }
    let flag = args[i]
    match flag {
      "--skip-autotuning" | "--no-timing-cache" => {
        guard !flags.contains(flag) else {
          raise @mtc.InvalidInput("duplicate \{flag}")
        }
        flags[flag] = true
      }
      "--save-config-yaml"
      | "--timing-cache"
      | "--report"
      | "--autotune-mode"
      | "--load-inputs" => {
        guard !values.contains(flag) else {
          raise @mtc.InvalidInput("duplicate \{flag}")
        }
        if flag == "--save-config-yaml" &&
          (i + 1 == args.length() || args[i + 1].has_prefix("-")) {
          values[flag] = ""
          continue
        }
        guard i + 1 < args.length() &&
          !args[i + 1].has_prefix("-") &&
          !args[i + 1].is_blank() else {
          raise @mtc.InvalidInput("missing value for \{flag}")
        }
        if flag == "--load-inputs" {
          inputs.push(args[i + 1])
        } else {
          values[flag] = args[i + 1]
        }
        continue i + 2
      }
      "--max-combinations" | "--repeats" | "--warm-up" => {
        counts[flag] = integer_option(args, i, counts.get(flag))
        continue i + 2
      }
      "--atol" | "--rtol" | "--threshold" => {
        guard !numbers.contains(flag) && i + 1 < args.length() else {
          raise @mtc.InvalidInput("duplicate or missing \{flag}")
        }
        let number = finite_value(args[i + 1])
        guard number >= 0 else {
          raise @mtc.InvalidInput("expected non-negative \{flag}")
        }
        numbers[flag] = number
        continue i + 2
      }
      _ => rest.push(flag)
    }
  }
  if flags.contains("--allow-python") &&
    (rest.contains("--plugin-dir") || trt.python_plugins.is_empty()) {
    rest.push("--allow-python")
  }
  if !trt.python_plugins.is_empty() {
    guard flags.contains("--allow-python") else {
      raise @mtc.InvalidInput(
        "--python-plugins requires --allow-python for trusted TensorRT code",
      )
    }
    trt.flags["--allow-python"] = true
    ignore(trt.settings(backend.device))
  }
  let options = parse_plugin("autotune", rest)
  let mode = values.get("--autotune-mode").unwrap_or("greedy")
  let warm = counts.get("--warm-up").unwrap_or(3)
  let repeats = counts.get("--repeats").unwrap_or(11)
  let budget = counts.get("--max-combinations").unwrap_or(1000)
  let threshold = numbers.get("--threshold").unwrap_or(0.1)
  let cache = values.get("--timing-cache")
  let reuse = !flags.contains("--no-timing-cache")
  let skip = flags.contains("--skip-autotuning")
  guard !skip || trt.python_plugins.is_empty() else {
    raise @mtc.InvalidInput(
      "--python-plugins needs an active TensorRT autotuning run",
    )
  }
  guard mode is ("greedy" | "exhaustive") &&
    warm >= 0 &&
    repeats > 0 &&
    budget > 0 &&
    threshold <= 1 else {
    raise @mtc.InvalidInput(
      "invalid tuning mode, warm-up, repeats, budget or threshold",
    )
  }
  guard inputs.is_empty() || generation.is_empty() else {
    raise @mtc.InvalidInput("choose generated inputs or --load-inputs")
  }
  guard cache is None || (reuse && !cpu && !skip) else {
    raise @mtc.InvalidInput(
      "--timing-cache requires TensorRT autotuning with caching enabled",
    )
  }
  guard !skip || options.output is None else {
    raise @mtc.InvalidInput(
      "use --save-config-yaml instead of -o when skipping autotuning",
    )
  }
  guard !cpu || (trt.is_empty() && backend.providers.length() <= 1) else {
    raise @mtc.InvalidInput(
      "expected a single provider and no TensorRT options for --onnxrt",
    )
  }
  guard cpu ||
    (
      !backend.has_providers() &&
      backend.threads is None &&
      backend.optimization is None &&
      !backend.no_cpu_fallback
    ) else {
    raise @mtc.InvalidInput("use --onnxrt for ONNX Runtime options")
  }
  for key in trt.values.keys() {
    guard key
      is ("--optimization-profile"
      | "--allocation-strategy"
      | "--weight-streaming-budget"
      | "--precision-constraints"
      | "--memory-pool-limit"
      | "--builder-optimization-level"
      | "--max-aux-streams"
      | "--tiling-optimization-level"
      | "--hardware-compatibility-level"
      | "--avg-timing-iters"
      | "--profiling-verbosity") else {
      raise @mtc.InvalidInput("unsupported autotuning option: \{key}")
    }
  }
  let save = match values.get("--save-config-yaml") {
    None if !skip => None
    Some(file) if !file.is_empty() => Some(file)
    _ => Some(options.relative("config.yaml"))
  }
  {
    options,
    generation,
    load_inputs: inputs,
    trt,
    settings: backend,
    cpu,
    skip,
    mode,
    budget,
    threshold,
    warm,
    repeats,
    atol: numbers.get("--atol").unwrap_or(1.0e-5),
    rtol: numbers.get("--rtol").unwrap_or(1.0e-5),
    report: values.get("--report"),
    save,
    cache,
    reuse,
  }
}

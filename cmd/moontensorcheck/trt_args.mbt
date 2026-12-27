// SPDX-License-Identifier: Apache-2.0

///|
let trt_usage =
  #|Usage: moontensorcheck convert MODEL.onnx --convert-to trt -o MODEL.engine
  #|       moontensorcheck convert MODEL.onnx --convert-to onnx-like-trt-network -o VIEW.onnx
  #|       TensorRT network views are for visualization only. Do not run them.
  #|       moontensorcheck run MODEL.onnx [--onnxrt] --trt [--save-engine MODEL.engine]
  #|       moontensorcheck run MODEL.engine [--optimization-profile N]
  #|       moontensorcheck inspect runtime --trt
  #|       moontensorcheck inspect capability MODEL.onnx
  #|       moontensorcheck inspect model MODEL.onnx --display-as trt [--show layers]
  #|       Use --trt or --convert-to trt for the same model inspection.
  #|       moontensorcheck inspect model MODEL.engine [--show layers] [--combine-tensor-info FILE] [--save-visual FILE.html] [--json]
  #|       moontensorcheck inspect model LAYERS.json --trt --show layers --combine-tensor-info FILE [--json]
  #|       moontensorcheck inspect model MODEL.onnx|REPORT.json --trt --save-visual FILE.html [--json]
  #|  --save-layer-info FILE             Save the layer inspector, including any statistics
  #|  --combine-tensor-info FILE         Match a saved first sample to detailed layer ports
  #|  --trt-min-shapes NAME:[D,...]...   Lower bounds
  #|  --trt-opt-shapes NAME:[D,...]...   Optimization point
  #|  --trt-max-shapes NAME:[D,...]...   Upper bounds
  #|  Repeat shape groups in order for multiple profiles.
  #|  --input-shapes NAME:[D,...]...     Concrete sample or fixed profile
  #|  --trt-outputs NAME...              Output names, patterns, or '*' for layer outputs
  #|  --trt-outputs-by-type TYPE...      Select by TensorRT layer type instead
  #|  --trt-exclude-outputs NAME...      Remove names or patterns after selection
  #|  --mark-debug NAME...              Emit intermediate tensors during inference
  #|  --mark-unfused-tensors-as-debug-tensors   Request available unfused tensors
  #|  --decomposable-attentions         Allow attention kernel decomposition
  #|  --debug-tensor-limit SIZE         Run only. Per-iteration bytes, default 8M, 0 disables
  #|  --tensor-datatypes NAME:TYPE...    Override named network I/O types (--tensor-dtypes)
  #|  --all-tensor-datatypes TYPE        Set all I/O types (--all-tensor-dtypes)
  #|  --tensor-formats NAME:[FMT,...]... Allowed formats for named network ports
  #|  --all-tensor-formats FMT...        Allowed formats for all network ports
  #|  --fp16 --bf16 --int8 --tf32 --fp8 --sparse-weights --strongly-typed
  #|  --direct-io --version-compatible --exclude-lean-runtime
  #|  --max-aux-streams N               Maximum auxiliary streams, 0 for a single stream
  #|  --tactic-sources [NAME...]        Replace the default tactic source mask
  #|  --tiling-optimization-level none|fast|moderate|full
  #|  --hardware-compatibility-level none|ampere_plus|same_compute_capability
  #|  --error-on-timing-cache-miss --disable-compilation-cache
  #|  --weight-streaming                 Enable streaming in a strongly typed engine
  #|  --weight-streaming-budget SIZE     Run/inspect a plan with -2, -1, bytes or 0..100%
  #|  --allocation-strategy MODE         static (default), profile or runtime
  #|  --preview-features [NAME...]       Enable only these mutable builder previews
  #|  --calibration-cache PATH           Read or create TensorRT INT8 scales
  #|  --calibration-data PATH            Input file or directory of batches
  #|  --data-loader-script FILE.py[:FUNC]  Trusted input factory for convert --int8
  #|  --calibration-base-class NAME      Default IInt8EntropyCalibrator2 (--calib-base-cls)
  #|  --quantile Q --regression-cutoff R Legacy calibration parameters
  #|  --precision-constraints prefer|obey --layer-precisions LAYER:DTYPE...
  #|  --builder-optimization-level 0..5 --avg-timing-iters N
  #|  --memory-pool-limit workspace:SIZE   Bytes or K, M, G suffix (--pool-limit)
  #|  --load-timing-cache FILE --save-timing-cache FILE
  #|  --load-tactics FILE --save-tactics FILE   Use instead of a timing cache
  #|    Also accepts --load-tactic-replay FILE and --save-tactic-replay FILE
  #|  --profiling-verbosity none|layer_names_only|detailed
  #|  --device N --plugins PATH... --allow-host-code
  #|  --onnx-flags NAME...               NATIVE_INSTANCENORM, ENABLE_PLUGIN_OVERRIDE
  #|  --plugin-instancenorm               Prefer the InstanceNormalization plugin
  #|  --python-plugins FILE.py... --allow-python   Register trusted TensorRT plugins
  #|  Use only trusted engines and plugins. See docs/TENSORRT.md for setup.

///|
priv struct TrtArgs {
  flags : Map[String, Bool]
  values : Map[String, String]
  shapes : Map[String, Array[Map[String, ReadOnlyArray[Int32]]]]
  mut preview_features : ReadOnlyArray[String]?
  mut tactic_sources : ReadOnlyArray[String]?
  mut onnx_flags : Array[String]?
  plugins : Array[String]
  python_plugins : Array[String]
  precisions : Map[String, String]
  mark_debug : Array[String]
  output_options : Map[String, Array[String]]
  io_options : Map[String, Array[String]]
}

///|
fn TrtArgs::new() -> TrtArgs {
  {
    flags: {},
    values: {},
    shapes: {},
    preview_features: None,
    tactic_sources: None,
    onnx_flags: None,
    plugins: [],
    python_plugins: [],
    precisions: {},
    mark_debug: [],
    output_options: {},
    io_options: {},
  }
}

///|
fn engine_path(path : String) -> Bool {
  let file = path.to_lower()
  file.has_suffix(".engine") ||
  file.has_suffix(".plan") ||
  file.has_suffix(".trt") ||
  rtx_path(file)
}

///|
fn named_shapes(
  args : ArrayView[String],
  shapes : Map[String, ReadOnlyArray[Int32]],
) -> Unit raise @mtc.InputError {
  guard !args.is_empty() else { raise @mtc.InvalidInput("missing shapes") }
  for value in args {
    guard value.rev_split_once(":") is Some((name, shape)) &&
      !name.is_empty() &&
      !shapes.contains(name.to_owned()) &&
      shape.has_prefix("[") &&
      shape.has_suffix("]") else {
      raise @mtc.InvalidInput("expected unique NAME:[D,...], got \{value}")
    }
    shapes[name.to_owned()] = parse_dims(
      if shape == "[]" {
        "[]"
      } else {
        shape[1:shape.length() - 1].to_owned()
      },
    )
  }
}

///|
fn TrtArgs::consume(
  self : TrtArgs,
  args : ArrayView[String],
  i : Int32,
) -> Int32 raise @mtc.InputError {
  let flag = match args[i] {
    "--profile" => "--optimization-profile"
    "--sparse" => "--sparse-weights"
    "--pool-limit" => "--memory-pool-limit"
    "--calib-base-cls" => "--calibration-base-class"
    "--load-tactic-replay" => "--load-tactics"
    "--save-tactic-replay" => "--save-tactics"
    "--tensor-dtypes" => "--tensor-datatypes"
    "--all-tensor-dtypes" => "--all-tensor-datatypes"
    value => value
  }
  match flag {
    "--trt"
    | "--allow-host-code"
    | "--allow-python"
    | "--strongly-typed"
    | "--mark-unfused-tensors-as-debug-tensors"
    | "--decomposable-attentions"
    | "--weight-streaming"
    | "--version-compatible"
    | "--plugin-instancenorm"
    | "--fp8"
    | "--direct-io"
    | "--exclude-lean-runtime"
    | "--error-on-timing-cache-miss"
    | "--disable-compilation-cache"
    | "--refittable"
    | "--sparse-weights"
    | "--fp16"
    | "--bf16"
    | "--int8"
    | "--tf32" => {
      self.flags[flag] = true
      i + 1
    }
    "--onnx-flags" => {
      let end = list_end(args, i + 1)
      guard self.onnx_flags is None && end > i + 1 else {
        raise @mtc.InvalidInput("duplicate or empty --onnx-flags")
      }
      self.onnx_flags = Some(args[i + 1:end].to_owned())
      end
    }
    "--preview-features" | "--tactic-sources" => {
      let end = list_end(args, i + 1)
      let names = ReadOnlyArray::from_array(args[i + 1:end].to_owned())
      if flag == "--preview-features" {
        guard self.preview_features is None else {
          raise @mtc.InvalidInput("duplicate --preview-features")
        }
        self.preview_features = Some(names)
      } else {
        guard self.tactic_sources is None else {
          raise @mtc.InvalidInput("duplicate --tactic-sources")
        }
        self.tactic_sources = Some(names)
      }
      end
    }
    "--optimization-profile"
    | "--allocation-strategy"
    | "--weight-streaming-budget"
    | "--debug-tensor-limit"
    | "--calibration-cache"
    | "--calibration-data"
    | "--calibration-base-class"
    | "--quantile"
    | "--regression-cutoff"
    | "--load-timing-cache"
    | "--save-timing-cache"
    | "--save-tactics"
    | "--load-tactics"
    | "--save-engine"
    | "--precision-constraints"
    | "--memory-pool-limit"
    | "--builder-optimization-level"
    | "--max-aux-streams"
    | "--tiling-optimization-level"
    | "--hardware-compatibility-level"
    | "--avg-timing-iters"
    | "--profiling-verbosity" => {
      guard !self.values.contains(flag) &&
        i + 1 < args.length() &&
        (
          !args[i + 1].has_prefix("-") ||
          (flag == "--weight-streaming-budget" && args[i + 1] is ("-2" | "-1"))
        ) &&
        !args[i + 1].is_blank() else {
        raise @mtc.InvalidInput("duplicate or missing value for \{flag}")
      }
      self.values[flag] = args[i + 1]
      i + 2
    }
    "--mark-debug" => {
      let end = list_end(args, i + 1)
      guard end > i + 1 else {
        raise @mtc.InvalidInput("missing TensorRT debug tensor name")
      }
      for name in args[i + 1:end] {
        self.mark_debug.push(name)
      }
      end
    }
    "--trt-outputs"
    | "--trt-outputs-by-type"
    | "--trt-exclude-outputs"
    | "--tensor-datatypes"
    | "--all-tensor-datatypes"
    | "--tensor-formats"
    | "--all-tensor-formats" => {
      let limit = list_end(args, i + 1)
      let end = if flag == "--all-tensor-datatypes" {
        limit.min(i + 2)
      } else {
        limit
      }
      guard end > i + 1 else {
        raise @mtc.InvalidInput("missing value for \{flag}")
      }
      let group = if flag.has_prefix("--trt-") {
        self.output_options
      } else {
        self.io_options
      }
      if !group.contains(flag) {
        group[flag] = []
      }
      for value in args[i + 1:end] {
        group[flag].push(value)
      }
      end
    }
    "--trt-min-shapes"
    | "--trt-opt-shapes"
    | "--trt-max-shapes"
    | "--plugins"
    | "--python-plugins"
    | "--layer-precisions" => {
      let end = list_end(args, i + 1)
      guard end > i + 1 else {
        raise @mtc.InvalidInput("missing value for \{flag}")
      }
      let values = args[i + 1:end]
      if flag is ("--plugins" | "--python-plugins") {
        let paths = if flag == "--plugins" {
          self.plugins
        } else {
          self.python_plugins
        }
        for path in values {
          paths.push(path)
        }
      } else if flag == "--layer-precisions" {
        for item in values {
          guard item.rev_split_once(":") is Some((name, dtype)) &&
            !self.precisions.contains(name.to_owned()) else {
            raise @mtc.InvalidInput("expected unique LAYER:DTYPE, got \{item}")
          }
          self.precisions[name.to_owned()] = dtype.to_owned()
        }
      } else {
        let shapes = Map([])
        named_shapes(values, shapes)
        if !self.shapes.contains(flag) {
          self.shapes[flag] = []
        }
        self.shapes[flag].push(shapes)
      }
      end
    }
    _ => i
  }
}

///|
fn TrtArgs::number(
  self : TrtArgs,
  flag : String,
) -> Int32? raise @mtc.InputError {
  guard self.values.get(flag) is Some(text) else { return None }
  let n = @string.parse_int(text) catch {
    _ => raise @mtc.InvalidInput("invalid integer for \{flag}: \{text}")
  }
  Some(n)
}

///|
fn TrtArgs::settings(
  self : TrtArgs,
  device : Int32?,
) -> @trt.Options raise @mtc.InputError {
  guard !self.flags.contains("--allow-python") ||
    !self.python_plugins.is_empty() else {
    raise @mtc.InvalidInput("--allow-python requires --python-plugins")
  }
  @trt.options(
    device?,
    profile?=self.number("--optimization-profile"),
    plugins=self.plugins,
    python_plugins=self.python_plugins,
    allow_python=self.flags.contains("--allow-python"),
    host_code=self.flags.contains("--allow-host-code"),
    allocation_strategy=self.allocation_strategy(),
    weight_streaming_budget?=self.weight_budget(),
    debug_tensor_limit?=self.debug_limit(),
  )
}

///|
fn TrtArgs::profiles(
  self : TrtArgs,
  sample : Map[String, ReadOnlyArray[Int32]],
) -> Array[Map[String, @trt.ShapeRange]] raise @mtc.InputError {
  let lo = self.shapes.get("--trt-min-shapes").unwrap_or([])
  let mid = self.shapes.get("--trt-opt-shapes").unwrap_or([])
  let hi = self.shapes.get("--trt-max-shapes").unwrap_or([])
  let count = lo.length().max(mid.length()).max(hi.length())
  let results = []
  if count == 0 && !sample.is_empty() {
    let profile = Map([])
    for name, dims in sample {
      profile[name] = @trt.shape_range(dims)
    }
    results.push(profile)
  }
  for list in [lo, mid, hi] {
    guard list.is_empty() || list.length() == count else {
      raise @mtc.InvalidInput(
        "expected matching numbers of min/opt/max profiles",
      )
    }
  }
  for i in 0..<count {
    let minimum = if lo.is_empty() { Map([]) } else { lo[i] }
    let optimum = if mid.is_empty() { Map([]) } else { mid[i] }
    let maximum = if hi.is_empty() { Map([]) } else { hi[i] }
    let profile = Map([])
    for group in [minimum, optimum, maximum] {
      for name, dims in group {
        guard (minimum.is_empty() || minimum.contains(name)) &&
          (optimum.is_empty() || optimum.contains(name)) &&
          (maximum.is_empty() || maximum.contains(name)) else {
          raise @mtc.InvalidInput(
            "inconsistent min/opt/max names for profile \{i}",
          )
        }
        if !profile.contains(name) {
          let opt = optimum.get(name).unwrap_or(dims)
          profile[name] = @trt.shape_range(
            opt,
            min?=minimum.get(name),
            max?=maximum.get(name),
          )
        }
      }
    }
    results.push(profile)
  }
  results
}

///|
fn workspace_bytes(value : String) -> Int64 raise @mtc.InputError {
  guard value.split_once(":") is Some(("workspace", raw)) else {
    raise @mtc.InvalidInput("expected workspace:SIZE")
  }
  let scale = match raw.to_owned().to_upper() {
    s if s.has_suffix("K") => 1024L
    s if s.has_suffix("M") => 1048576L
    s if s.has_suffix("G") => 1073741824L
    _ => 1L
  }
  let text = if scale == 1L { raw } else { raw[:raw.length() - 1] }
  let n = @string.parse_int64(text) catch {
    _ => raise @mtc.InvalidInput("invalid workspace size: \{raw}")
  }
  guard n > 0 && n <= 9007199254740991L / scale else {
    raise @mtc.InvalidInput("workspace size out of range")
  }
  n * scale
}

///|
fn TrtArgs::parser(
  self : TrtArgs,
) -> @trt.OnnxParserOptions? raise @mtc.InputError {
  let plugin_instancenorm = self.flags.contains("--plugin-instancenorm")
  if self.onnx_flags is None && !plugin_instancenorm {
    return None
  }
  Some(
    @trt.onnx_parser_options(
      flags=self.onnx_flags.unwrap_or([])[:],
      plugin_instancenorm~,
    ),
  )
}

///|
fn TrtArgs::controls(
  self : TrtArgs,
) -> @trt.BuilderControls? raise @mtc.InputError {
  let max_aux_streams = self.number("--max-aux-streams")
  let tiling_optimization_level = self.values.get("--tiling-optimization-level")
  let hardware_compatibility_level = self.values.get(
    "--hardware-compatibility-level",
  )
  let fp8 = self.flags.contains("--fp8")
  let direct_io = self.flags.contains("--direct-io")
  let exclude_lean_runtime = self.flags.contains("--exclude-lean-runtime")
  let error_on_timing_cache_miss = self.flags.contains(
    "--error-on-timing-cache-miss",
  )
  let disable_compilation_cache = self.flags.contains(
    "--disable-compilation-cache",
  )
  if max_aux_streams is None &&
    self.tactic_sources is None &&
    tiling_optimization_level is None &&
    hardware_compatibility_level is None &&
    !fp8 &&
    !direct_io &&
    !exclude_lean_runtime &&
    !error_on_timing_cache_miss &&
    !disable_compilation_cache {
    return None
  }
  Some(
    @trt.builder_controls(
      max_aux_streams?,
      tactic_sources?=self.tactic_sources,
      tiling_optimization_level?,
      hardware_compatibility_level?,
      fp8~,
      direct_io~,
      exclude_lean_runtime~,
      error_on_timing_cache_miss~,
      disable_compilation_cache~,
    ),
  )
}

///|
fn TrtArgs::builder(
  self : TrtArgs,
  replay : @tactics.Replay?,
  sample : Map[String, ReadOnlyArray[Int32]],
  overrides~ : Map[String, String] = {},
  calibration? : @trt.Calibration,
) -> @trt.Config raise @mtc.InputError {
  let workspace = if self.values.get("--memory-pool-limit") is Some(raw) {
    workspace_bytes(raw)
  } else {
    0L
  }
  let precisions = self.precisions.copy()
  for name, dtype in overrides {
    precisions[name] = dtype
  }
  @trt.config(
    profiles=self.profiles(sample),
    outputs?=self.selection(),
    io?=self.io(),
    diagnostics?=self.diagnostics(),
    fp16=self.flags.contains("--fp16"),
    bf16=self.flags.contains("--bf16"),
    tf32=self.flags.contains("--tf32"),
    int8=self.flags.contains("--int8"),
    calibration?,
    strongly_typed=self.flags.contains("--strongly-typed"),
    weight_streaming=self.flags.contains("--weight-streaming"),
    version_compatible=self.flags.contains("--version-compatible"),
    refittable=self.flags.contains("--refittable"),
    sparse=self.flags.contains("--sparse-weights"),
    precision_constraints?=self.values.get("--precision-constraints"),
    precisions~,
    workspace~,
    optimization_level?=self.number("--builder-optimization-level"),
    timing_iterations?=self.number("--avg-timing-iters"),
    preview_features?=self.preview_features,
    controls?=self.controls(),
    parser?=self.parser(),
    verbosity?=self.values.get("--profiling-verbosity"),
    timing_cache?=self.values.get("--load-timing-cache"),
    collect_timing=self.values.contains("--save-timing-cache"),
    tactics?=replay,
    collect_tactics=self.values.contains("--save-tactics"),
  )
}

///|
fn TrtArgs::selection(
  self : TrtArgs,
) -> @trt.OutputSelection? raise @mtc.InputError {
  if self.output_options.is_empty() {
    return None
  }
  Some(
    @trt.select_outputs(
      names=self.output_options.get("--trt-outputs").unwrap_or([])[:],
      layer_types=self.output_options.get("--trt-outputs-by-type").unwrap_or([])[:],
      exclude=self.output_options.get("--trt-exclude-outputs").unwrap_or([])[:],
    ),
  )
}

///|
fn TrtArgs::has_builder_args(
  self : TrtArgs,
  allow_network~ : Bool = false,
  allow_parser~ : Bool = false,
) -> Bool {
  (
    !allow_network &&
    (
      !self.output_options.is_empty() ||
      !self.io_options.is_empty() ||
      !self.mark_debug.is_empty()
    )
  ) ||
  !self.shapes.is_empty() ||
  self.preview_features is Some(_) ||
  self.tactic_sources is Some(_) ||
  (!allow_network && !allow_parser && self.onnx_flags is Some(_)) ||
  !self.precisions.is_empty() ||
  self.flags
  .keys()
  .any(k => {
    !(k is ("--trt" | "--allow-host-code" | "--allow-python")) &&
    !((allow_network || allow_parser) && k == "--plugin-instancenorm") &&
    !(allow_network &&
    k
    is ("--strongly-typed"
    | "--mark-unfused-tensors-as-debug-tensors"
    | "--decomposable-attentions"))
  }) ||
  self.values
  .keys()
  .any(k => {
    !(k
    is ("--optimization-profile"
    | "--weight-streaming-budget"
    | "--debug-tensor-limit"
    | "--allocation-strategy"))
  })
}

///|
fn TrtArgs::is_empty(self : TrtArgs) -> Bool {
  self.flags.is_empty() &&
  self.mark_debug.is_empty() &&
  self.output_options.is_empty() &&
  self.io_options.is_empty() &&
  self.values.is_empty() &&
  self.preview_features is None &&
  self.tactic_sources is None &&
  self.onnx_flags is None &&
  self.shapes.is_empty() &&
  self.precisions.is_empty() &&
  self.plugins.is_empty() &&
  self.python_plugins.is_empty()
}

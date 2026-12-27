// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/trt/config.py. The native module applies
// precision settings, optimization profiles and cache options to the SDK.

///|
/// Settings shared by engine loading, inspection and construction.
struct Options {
  library : String
  profile : Int32
  device : Int32
  plugins : ReadOnlyArray[String]
  python_plugins : ReadOnlyArray[String]
  timeout_ms : Int32
  host_code : Bool
  allocation_strategy : AllocationStrategy
  weight_budget : Json?
  debug_tensor_limit : Int32?
}

///|
/// Select the optional module, CUDA device and optimization profile.
/// Pass only trusted plugins and engines. Embedded host code is disabled
/// unless explicitly enabled for a version-compatible engine. Python plugins
/// require allow_python and run in a fresh process per build or active session.
/// By default the SDK preallocates for the largest optimization profile.
/// Weight budgets require a plan built with weight_streaming=true.
/// debug_tensor_limit defaults to 8 MiB per inference, measured before
/// unpacking. Set it to 0 to suppress optional debug tensors.
pub fn options(
  device~ : Int32 = 0,
  profile~ : Int32 = 0,
  library? : String,
  plugins~ : ArrayView[String] = [],
  python_plugins~ : ArrayView[String] = [],
  allow_python~ : Bool = false,
  timeout_ms~ : Int32 = 120000,
  host_code~ : Bool = false,
  allocation_strategy~ : AllocationStrategy = Static,
  weight_streaming_budget? : WeightBudget,
  debug_tensor_limit? : Int32,
) -> Options raise @mtc.InputError {
  guard device >= 0 && profile >= 0 else {
    raise @mtc.InvalidInput("TensorRT device and profile must be nonnegative")
  }
  guard debug_tensor_limit.unwrap_or(0) >= 0 else {
    raise @mtc.InvalidInput("negative TensorRT debug tensor limit")
  }
  let library = library.unwrap_or(
    @env.get_env_var("MTC_TRT_BRIDGE").unwrap_or("libmtc_trt.so"),
  )
  valid_name(library)
  for path in plugins {
    valid_name(path)
  }
  guard python_plugins.is_empty() || allow_python else {
    raise @mtc.InvalidInput(
      "--python-plugins requires --allow-python for trusted TensorRT code",
    )
  }
  guard timeout_ms > 0 else {
    raise @mtc.InvalidInput(
      "expected a positive TensorRT plugin worker timeout",
    )
  }
  let seen = Map([])
  for path in python_plugins {
    valid_name(path)
    guard path.has_suffix(".py") && !seen.contains(path) else {
      raise @mtc.InvalidInput("expected unique .py plugin files: \{path}")
    }
    seen[path] = true
  }
  {
    library,
    device,
    profile,
    plugins: ReadOnlyArray::from_array(plugins.to_owned()),
    python_plugins: ReadOnlyArray::from_array(python_plugins.to_owned()),
    timeout_ms,
    host_code,
    allocation_strategy,
    debug_tensor_limit,
    weight_budget: match weight_streaming_budget {
      Some(budget) => Some(budget.encode())
      None => None
    },
  }
}

///|
/// Immutable TensorRT builder settings.
#derive(ToJson)
struct Config {
  profiles : Array[Map[String, ShapeRange]]
  outputs : OutputSelection?
  io : IOConstraints?
  diagnostics : Diagnostics?
  fp16 : Bool
  bf16 : Bool
  int8 : Bool
  calibration : Calibration?
  tf32 : Bool
  sparse : Bool
  strongly_typed : Bool
  weight_streaming : Bool
  version_compatible : Bool
  refittable : Bool
  precisions : Map[String, String]
  precision_constraints : String
  workspace : Double
  optimization_level : Int32
  timing_iterations : Int32
  preview_features : ReadOnlyArray[String]?
  controls : BuilderControls?
  parser : OnnxParserOptions?
  verbosity : String
  timing_cache : String
  collect_timing : Bool
  tactics : Json
  collect_tactics : Bool
}

///|
/// Configure the ONNX builder. Missing dynamic extents default to one.
/// An input shape tensor requires explicit values in every profile.
/// Reuse a compatible cache with timing_cache. Set collect_timing to return
/// a new serialized cache with the engine.
pub fn config(
  profiles~ : ArrayView[Map[String, ShapeRange]] = [],
  outputs? : OutputSelection,
  io? : IOConstraints,
  diagnostics? : Diagnostics,
  fp16~ : Bool = false,
  bf16~ : Bool = false,
  int8~ : Bool = false,
  calibration? : Calibration,
  tf32~ : Bool = false,
  sparse~ : Bool = false,
  strongly_typed~ : Bool = false,
  weight_streaming~ : Bool = false,
  version_compatible~ : Bool = false,
  refittable~ : Bool = false,
  precisions~ : Map[String, String] = {},
  precision_constraints~ : String = "none",
  workspace~ : Int64 = 0L,
  optimization_level~ : Int32 = 3,
  timing_iterations~ : Int32 = 1,
  preview_features? : ReadOnlyArray[String],
  controls? : BuilderControls,
  parser? : OnnxParserOptions,
  verbosity~ : String = "detailed",
  timing_cache? : String,
  collect_timing~ : Bool = false,
  tactics? : @tactics.Replay,
  collect_tactics~ : Bool = false,
) -> Config raise @mtc.InputError {
  guard !weight_streaming || strongly_typed else {
    raise @mtc.InvalidInput(
      "TensorRT weight streaming requires --strongly-typed",
    )
  }
  guard calibration is None || int8 else {
    raise @mtc.InvalidInput("calibration requires INT8")
  }
  if controls is Some(c) {
    guard !c.exclude_lean_runtime || version_compatible else {
      raise @mtc.InvalidInput(
        "--exclude-lean-runtime requires --version-compatible",
      )
    }
    guard !c.fp8 || !strongly_typed else {
      raise @mtc.InvalidInput("strong typing conflicts with --fp8")
    }
    guard (!c.error_on_timing_cache_miss && !c.disable_compilation_cache) ||
      (tactics is None && !collect_tactics) else {
      raise @mtc.InvalidInput("tactic selection disables timing cache controls")
    }
  }
  guard !strongly_typed ||
    (
      !fp16 &&
      !bf16 &&
      !int8 &&
      precisions.is_empty() &&
      precision_constraints == "none"
    ) else {
    raise @mtc.InvalidInput("strong typing conflicts with precision overrides")
  }
  guard workspace >= 0L &&
    workspace <= 9007199254740991L &&
    optimization_level >= 0 &&
    optimization_level <= 5 &&
    timing_iterations > 0 else {
    raise @mtc.InvalidInput(
      "invalid workspace, builder optimization level or timing count",
    )
  }
  guard verbosity is ("none" | "layer_names_only" | "detailed") &&
    precision_constraints is ("none" | "prefer" | "obey") else {
    raise @mtc.InvalidInput(
      "invalid profiling verbosity or precision constraint",
    )
  }
  guard precisions.is_empty() || precision_constraints != "none" else {
    raise @mtc.InvalidInput(
      "layer precisions require prefer or obey constraints",
    )
  }
  for layer, dtype in precisions {
    valid_name(layer)
    guard dtype is ("float32" | "float16" | "bfloat16" | "int8") else {
      raise @mtc.InvalidInput("unsupported precision for \{layer}: \{dtype}")
    }
  }
  guard (tactics is None && !collect_tactics) ||
    (timing_cache is None && !collect_timing) else {
    raise @mtc.InvalidInput(
      "tactic selection and timing caches are mutually exclusive",
    )
  }
  if timing_cache is Some(path) {
    valid_name(path)
  }
  let snapshot = []
  for profile in profiles {
    for name, _ in profile {
      valid_name(name)
    }
    snapshot.push(profile.copy())
  }
  {
    profiles: snapshot,
    outputs,
    io,
    diagnostics,
    fp16,
    bf16,
    int8,
    calibration,
    tf32,
    sparse,
    strongly_typed,
    weight_streaming,
    version_compatible,
    refittable,
    precisions: precisions.copy(),
    precision_constraints,
    workspace: workspace.to_double(),
    optimization_level,
    timing_iterations,
    controls,
    parser: parser.map(p => p.for_build(version_compatible~, controls?)),
    preview_features: match preview_features {
      None => None
      Some(names) => Some(preview_names(names))
    },
    verbosity,
    timing_cache: timing_cache.unwrap_or(""),
    collect_timing,
    tactics: if tactics is Some(record) {
      @json.to_json(record)
    } else {
      Json::null()
    },
    collect_tactics,
  }
}

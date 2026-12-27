// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/template/subtool/trt_config.py. The emitted
// loader calls the TensorRT API directly and returns the configured object.

///|
/// Generate a Python load_config(builder, network) entry point.
/// A path to an existing entropy calibration cache can be supplied for INT8.
pub fn trt_config(
  config : @trt.Config,
  calibration_cache? : String,
) -> String raise @mtc.InputError {
  guard @json.to_json(config) is Object(options) else {
    raise @mtc.InvalidInput("invalid TensorRT configuration")
  }
  if options.get("outputs") is Some(Object(_)) {
    raise @mtc.InvalidInput(
      "select outputs on the network before configuring the builder",
    )
  }
  if options.get("diagnostics") is Some(Object(_)) {
    raise @mtc.InvalidInput("configure TensorRT diagnostics on the network")
  }
  guard !options.contains("parser") else {
    raise @mtc.InvalidInput("set ONNX parser flags on the network template")
  }
  if options.get("io") is Some(Object(_)) {
    raise @mtc.InvalidInput(
      "set I/O constraints on the network before configuring the builder",
    )
  }
  guard options.get("collect_timing") is Some(false) &&
    options.get("collect_tactics") is Some(false) &&
    options.get("tactics") is Some(Null) &&
    !options.contains("calibration") else {
    raise @mtc.InvalidInput(
      "config templates do not embed tactic records or calibration batches",
    )
  }
  if calibration_cache is Some(path) {
    check_path(path)
    guard options.get("int8") is Some(true) else {
      raise @mtc.InvalidInput("calibration cache requires --int8")
    }
    options["calibration_cache"] = @json.to_json(path)
  }
  for key in ["collect_timing", "collect_tactics", "tactics", "strongly_typed"] {
    options.remove(key)
  }
  let imports =
    #|from pathlib import Path
    #|
    #|import tensorrt as trt
  let program =
    #|def _profiles(builder, network, config):
    #|    inputs = [network.get_input(i) for i in range(network.num_inputs)]
    #|    names = {tensor.name for tensor in inputs}
    #|    profiles = SETTINGS["profiles"]
    #|    if not profiles and any(t.is_shape_tensor or -1 in t.shape for t in inputs):
    #|        profiles = [{}]
    #|    last = None
    #|    for ranges in profiles:
    #|        if set(ranges) - names:
    #|            raise ValueError(f"Unknown profile inputs: {set(ranges) - names}")
    #|        last = builder.create_optimization_profile()
    #|        for tensor in inputs:
    #|            name = tensor.name
    #|            if tensor.is_shape_tensor and name not in ranges:
    #|                raise ValueError(f"Missing profile values for shape tensor {name}")
    #|            shape = tuple(1 if dim == -1 else dim for dim in tensor.shape)
    #|            limits = [ranges.get(name, {}).get(k, shape) for k in ("min", "opt", "max")]
    #|            setter = last.set_shape_input if tensor.is_shape_tensor else last.set_shape
    #|            setter(name, *limits)
    #|        if not last or config.add_optimization_profile(last) < 0:
    #|            raise ValueError("Invalid optimization profile")
    #|    return last
    #|
    #|
    #|def _precision(network, config):
    #|    flag = trt.BuilderFlag
    #|    for key in ("fp16", "bf16", "int8", "tf32"):
    #|        option = getattr(flag, key.upper())
    #|        if SETTINGS[key]:
    #|            config.set_flag(option)
    #|        else:
    #|            config.clear_flag(option)
    #|    constraint = SETTINGS["precision_constraints"]
    #|    if constraint != "none":
    #|        config.set_flag(getattr(flag, constraint.upper() + "_PRECISION_CONSTRAINTS"))
    #|    precisions = SETTINGS["precisions"]
    #|    missing = set(precisions) - {"*"}
    #|    for layer in network:
    #|        dtype = precisions.get(layer.name, precisions.get("*"))
    #|        if dtype:
    #|            layer.precision = getattr(trt, dtype)
    #|            missing.discard(layer.name)
    #|    if missing:
    #|        raise ValueError(f"Unknown layer names: {sorted(missing)}")
    #|
    #|
    #|def _calibrate(network, config, profile):
    #|    if not SETTINGS["int8"]:
    #|        return
    #|    if any(n.type in (trt.LayerType.QUANTIZE, trt.LayerType.DEQUANTIZE) for n in network):
    #|        return
    #|    if "calibration_cache" not in SETTINGS:
    #|        raise ValueError("Set calibration_cache or implement your own INT8 calibrator")
    #|
    #|    class Calibrator(trt.IInt8EntropyCalibrator2):
    #|        def get_batch_size(self):
    #|            return 1
    #|
    #|        def get_batch(self, names):
    #|            raise RuntimeError("The calibration cache was rejected")
    #|
    #|        def read_calibration_cache(self):
    #|            return Path(SETTINGS["calibration_cache"]).read_bytes()
    #|
    #|        def write_calibration_cache(self, cache):
    #|            raise RuntimeError("Expected a read-only calibration cache")
    #|
    #|    if profile is not None and not config.set_calibration_profile(profile):
    #|        raise ValueError("Invalid calibration profile")
    #|    config.int8_calibrator = Calibrator()
    #|
    #|
    #|def _controls(config, controls):
    #|    for key, enum in (
    #|        ("hardware_compatibility_level", "HardwareCompatibilityLevel"),
    #|        ("tiling_optimization_level", "TilingOptimizationLevel"),
    #|    ):
    #|        if key in controls:
    #|            level = getattr(getattr(trt, enum), controls[key])
    #|            setattr(config, key, level)
    #|            if getattr(config, key) != level:
    #|                raise ValueError(f"TensorRT rejected {key}")
    #|    if "max_aux_streams" in controls:
    #|        config.max_aux_streams = controls["max_aux_streams"]
    #|        if config.max_aux_streams != controls["max_aux_streams"]:
    #|            raise ValueError("TensorRT rejected auxiliary stream limit")
    #|    if "tactic_sources" in controls:
    #|        mask = 0
    #|        for name in controls["tactic_sources"]:
    #|            mask |= 1 << int(getattr(trt.TacticSource, name))
    #|        if not config.set_tactic_sources(mask) or config.get_tactic_sources() != mask:
    #|            raise ValueError("TensorRT rejected tactic sources")
    #|    for key in ("fp8", "direct_io", "exclude_lean_runtime",
    #|                "error_on_timing_cache_miss", "disable_compilation_cache"):
    #|        if controls.get(key):
    #|            flag = getattr(trt.BuilderFlag, key.upper())
    #|            config.set_flag(flag)
    #|            if not config.get_flag(flag):
    #|                raise ValueError(f"TensorRT rejected {key}")
    #|
    #|
    #|def load_config(builder, network):
    #|    """Create a builder configuration. Add custom options before returning."""
    #|    config = builder.create_builder_config()
    #|    preview = SETTINGS.get("preview_features")
    #|    if preview is not None:
    #|        for name in ("ALIASED_PLUGIN_IO_10_03", "RUNTIME_ACTIVATION_RESIZE_10_10", "MULTIDEVICE_RUNTIME_10_16"):
    #|            feature = getattr(trt.PreviewFeature, name, None)
    #|            if feature is None:
    #|                if name in preview:
    #|                    raise ValueError(f"Unsupported TensorRT preview feature: {name}")
    #|                continue
    #|            config.set_preview_feature(feature, name in preview)
    #|            if config.get_preview_feature(feature) != (name in preview):
    #|                raise ValueError(f"TensorRT rejected preview feature: {name}")
    #|    _precision(network, config)
    #|    for key, option in (
    #|        ("sparse", trt.BuilderFlag.SPARSE_WEIGHTS),
    #|        ("refittable", trt.BuilderFlag.REFIT),
    #|        ("version_compatible", trt.BuilderFlag.VERSION_COMPATIBLE),
    #|        ("weight_streaming", trt.BuilderFlag.WEIGHT_STREAMING),
    #|    ):
    #|        if SETTINGS[key]:
    #|            config.set_flag(option)
    #|    controls = SETTINGS.get("controls", {})
    #|    _controls(config, controls)
    #|    config.builder_optimization_level = SETTINGS["optimization_level"]
    #|    config.avg_timing_iterations = SETTINGS["timing_iterations"]
    #|    config.profiling_verbosity = getattr(trt.ProfilingVerbosity, SETTINGS["verbosity"].upper())
    #|    if SETTINGS["workspace"]:
    #|        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(SETTINGS["workspace"]))
    #|    if SETTINGS["timing_cache"] or controls.get("error_on_timing_cache_miss"):
    #|        path = SETTINGS["timing_cache"]
    #|        cache = config.create_timing_cache(Path(path).read_bytes() if path else b"")
    #|        if not config.set_timing_cache(cache, False):
    #|            raise ValueError("Incompatible timing cache")
    #|    profile = _profiles(builder, network, config)
    #|    _calibrate(network, config, profile)
    #|    return config
  script(Json::object(options), imports, program)
}

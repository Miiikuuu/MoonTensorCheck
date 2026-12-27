// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy CreateConfig. A missing option preserves the SDK
// default. In particular, an explicit empty tactic list disables all sources.

///|
/// Optional optimization, compatibility and cache settings for a build.
#derive(ToJson)
struct BuilderControls {
  max_aux_streams : Int32?
  tactic_sources : ReadOnlyArray[String]?
  tiling_optimization_level : String?
  hardware_compatibility_level : String?
  fp8 : Bool
  direct_io : Bool
  exclude_lean_runtime : Bool
  error_on_timing_cache_miss : Bool
  disable_compilation_cache : Bool
}

///|
/// Set upper bounds on parallelism and choose builder tactic sources.
/// Names are case-insensitive. Zero auxiliary streams enforces one stream.
/// The SDK can use fewer auxiliary streams than the requested maximum.
pub fn builder_controls(
  max_aux_streams? : Int32,
  tactic_sources? : ReadOnlyArray[String],
  tiling_optimization_level? : String,
  hardware_compatibility_level? : String,
  fp8~ : Bool = false,
  direct_io~ : Bool = false,
  exclude_lean_runtime~ : Bool = false,
  error_on_timing_cache_miss~ : Bool = false,
  disable_compilation_cache~ : Bool = false,
) -> BuilderControls raise @mtc.InputError {
  guard max_aux_streams.unwrap_or(0) >= 0 else {
    raise @mtc.InvalidInput(
      "TensorRT max auxiliary streams must be non-negative",
    )
  }
  let tiling = tiling_optimization_level.map(s => s.to_upper())
  guard tiling is (None | Some("NONE" | "FAST" | "MODERATE" | "FULL")) else {
    raise @mtc.InvalidInput("invalid TensorRT tiling optimization level")
  }
  let compatibility = hardware_compatibility_level.map(s => s.to_upper())
  guard compatibility
    is (None | Some("NONE" | "AMPERE_PLUS" | "SAME_COMPUTE_CAPABILITY")) else {
    raise @mtc.InvalidInput("invalid TensorRT hardware compatibility level")
  }
  guard !fp8 || compatibility != Some("AMPERE_PLUS") else {
    raise @mtc.InvalidInput("TensorRT FP8 plugins conflict with AMPERE_PLUS")
  }
  let sources = tactic_sources.map(names => {
    let selected = Map([])
    for name in names {
      let key = name.to_upper()
      guard key
        is ("CUBLAS"
        | "CUBLAS_LT"
        | "CUDNN"
        | "EDGE_MASK_CONVOLUTIONS"
        | "JIT_CONVOLUTIONS") else {
        raise @mtc.InvalidInput("unknown TensorRT tactic source: \{name}")
      }
      guard compatibility is (None | Some("NONE")) ||
        !(key is ("CUBLAS" | "CUBLAS_LT" | "CUDNN")) else {
        raise @mtc.InvalidInput(
          "hardware compatibility disables tactic source \{key}",
        )
      }
      selected[key] = true
    }
    ReadOnlyArray::from_array(selected.keys().to_array())
  })
  {
    max_aux_streams,
    tactic_sources: sources,
    tiling_optimization_level: tiling,
    hardware_compatibility_level: compatibility,
    fp8,
    direct_io,
    exclude_lean_runtime,
    error_on_timing_cache_miss,
    disable_compilation_cache,
  }
}

///|
fn verify_controls(
  metadata : Map[String, Json],
  controls : BuilderControls?,
) -> Unit raise @mtc.InputError {
  if controls is Some(requested) {
    guard metadata.get("controls") == Some(@json.to_json(requested)) else {
      raise @mtc.InvalidInput(
        "missing or inconsistent TensorRT builder controls, rebuild the optional module",
      )
    }
  }
}

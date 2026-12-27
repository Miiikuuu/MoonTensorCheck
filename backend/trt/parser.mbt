// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy TrtOnnxFlagArgs and NetworkFromOnnxBase.

///|
/// An explicit ONNX parser mask and an optional final InstanceNorm override.
#derive(ToJson)
struct OnnxParserOptions {
  flags : ReadOnlyArray[String]
  plugin_instancenorm : Bool
}

///|
/// With no flags, retain SDK defaults. A nonempty list replaces the mask.
/// The plugin override clears NATIVE_INSTANCENORM after mask selection.
pub fn onnx_parser_options(
  flags~ : ArrayView[String] = [],
  plugin_instancenorm~ : Bool = false,
) -> OnnxParserOptions raise @mtc.InputError {
  let names = Map([])
  for name in flags {
    let key = name.to_upper()
    guard key is ("NATIVE_INSTANCENORM" | "ENABLE_PLUGIN_OVERRIDE") else {
      raise @mtc.InvalidInput("unsupported TensorRT ONNX parser flag: \{name}")
    }
    names[key] = true
  }
  {
    flags: ReadOnlyArray::from_array(names.keys().to_array()),
    plugin_instancenorm,
  }
}

///|
/// Resolve parser settings for a build, including any inspection pass
/// needed for calibration or debugging before engine creation.
pub fn OnnxParserOptions::for_build(
  self : OnnxParserOptions,
  version_compatible~ : Bool = false,
  controls? : BuilderControls,
) -> OnnxParserOptions raise @mtc.InputError {
  let level = controls.bind(c => c.hardware_compatibility_level)
  let unrestricted = !version_compatible && level is (None | Some("NONE"))
  guard !self.plugin_instancenorm || unrestricted else {
    raise @mtc.InvalidInput(
      "compatible TensorRT engines require native InstanceNormalization",
    )
  }
  if unrestricted ||
    self.flags.is_empty() ||
    self.flags.contains("NATIVE_INSTANCENORM") {
    return self
  }
  let flags = self.flags.iter().to_array()
  flags.push("NATIVE_INSTANCENORM")
  { ..self, flags: ReadOnlyArray::from_array(flags), }
}

///|
fn verify_parser(
  metadata : Json,
  parser : OnnxParserOptions?,
) -> Unit raise @mtc.InputError {
  if parser is Some(requested) {
    guard metadata is Object(fields) &&
      fields.get("onnx_parser") == Some(@json.to_json(requested)) else {
      raise @mtc.InvalidInput(
        "missing or inconsistent TensorRT parser flags, rebuild the optional module",
      )
    }
  }
}

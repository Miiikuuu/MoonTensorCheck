// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/onnx/loader.py (OnnxFromTfGraph).
// The optional interpreter returns one binary model to the MoonBit caller.

///|
/// Convert a trusted TensorFlow source to an editable ONNX model. Port
/// aliases become ONNX names. The default opset and optimizations follow
/// Polygraphy. This operation does not write files or run inference.
pub fn to_onnx(
  settings : Options,
  opset~ : Int32 = 11,
  optimize~ : Bool = true,
) -> @onnx.Model raise @mtc.InputError {
  guard opset > 0 else {
    raise @mtc.InvalidInput("expected a positive ONNX opset")
  }
  for key in ["save_pb", "timeline", "tensorboard"] {
    guard settings.config is Object(fields) && fields.get(key) is Some(Null) else {
      raise @mtc.InvalidInput(
        "TensorFlow graph and timeline exports are unavailable during ONNX conversion",
      )
    }
  }
  let config : Json = {
    "settings": settings.config,
    "opset": @json.to_json(opset),
    "optimize": @json.to_json(optimize),
  }
  let session = @worker.start(
    tensorflow_adapter + "\n" + export_code + "\ncreate_session = OnnxExport\n",
    config,
    interpreter?=@env.get_env_var("MTC_TF_PYTHON"),
    timeout_ms=settings.timeout_ms,
  )
  defer session.close()
  let (outputs, _) = session.packed().infer([])
  guard outputs[:] is [model] &&
    model.name == "onnx" &&
    model.dtype == U8 &&
    !model.data.is_empty() else {
    raise @mtc.InvalidInput("malformed TensorFlow conversion response")
  }
  @onnx.parse(model.data)
}

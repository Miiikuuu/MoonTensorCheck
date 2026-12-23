// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/trt/calibrator.py. Pack each input batch
// once, then lend the immutable byte buffers to synchronous SDK callbacks.

///|
#derive(ToJson)
priv struct CalibrationInput {
  name : String
  shape : ReadOnlyArray[Int32]
  dtype : String
}

///|
/// Accumulates packed input batches. Each batch is checked against the
/// first one and can be released as soon as push returns.
struct CalibrationFeed {
  inputs : Array[CalibrationInput]
  buffers : Array[Bytes]
}

///|
/// Create an empty calibration feed.
pub fn CalibrationFeed::new() -> CalibrationFeed {
  { inputs: [], buffers: [], }
}

///|
/// Supply one named feed. Non-index activation data is converted to FP32,
/// matching TensorRT's calibration input contract.
pub fn CalibrationFeed::push(
  self : CalibrationFeed,
  batch : @mtc.Tensors,
) -> Unit raise @mtc.InputError {
  let first = self.inputs.is_empty()
  let tensors = batch.tensors()
  let spec = if first { [] } else { self.inputs }
  if first {
    for tensor in tensors {
      valid_name(tensor.name)
      let dtype = match tensor.dtype {
        "int32" | "int64" | "bool" => tensor.dtype
        _ => "float32"
      }
      spec.push({ name: tensor.name, shape: tensor.shape, dtype, })
    }
  }
  guard !spec.is_empty() && spec.length() == tensors.length() else {
    raise @mtc.InvalidInput(
      "expected the same nonempty inputs in every calibration batch",
    )
  }
  let next = []
  for item in spec {
    guard batch.get(item.name) is Some(tensor) &&
      tensor.shape == item.shape &&
      !tensor.data.is_empty() else {
      raise @mtc.InvalidInput(
        "\{item.name}: missing, empty, non-finite or mismatched calibration input",
      )
    }
    let input = if item.dtype == "float32" {
      guard tensor.data.iter().all(x => Float::from_double(x).is_finite()) else {
        raise @mtc.InvalidInput("\{item.name}: invalid FP32 calibration data")
      }
      { ..tensor, dtype: "float32", }
    } else {
      guard tensor.dtype == item.dtype else {
        raise @mtc.InvalidInput("\{item.name}: calibration input type mismatch")
      }
      tensor
    }
    next.push(@mtc.tensor_bytes(input))
  }
  if first {
    for item in spec {
      self.inputs.push(item)
    }
  }
  for bytes in next {
    self.buffers.push(bytes)
  }
}

///|
/// Immutable settings and either prepacked input batches or a cache.
struct Calibration {
  algorithm : String
  quantile : Double
  regression_cutoff : Double
  inputs : Array[CalibrationInput]
  buffers : FixedArray[Bytes]
}

///|
/// Iterate over the immutable calibration buffers, in batch-major order.
pub fn Calibration::buffers(self : Calibration) -> Iter[Bytes] {
  self.buffers.iter()
}

///|
/// Serialize the descriptors only. Calibration inputs stay in binary form.
pub impl ToJson for Calibration with fn to_json(self) {
  let batches = if self.inputs.is_empty() {
    0
  } else {
    self.buffers.length() / self.inputs.length()
  }
  {
    "algorithm": @json.to_json(self.algorithm),
    "quantile": @json.to_json(self.quantile),
    "regression_cutoff": @json.to_json(self.regression_cutoff),
    "inputs": @json.to_json(self.inputs),
    "batches": @json.to_json(batches),
  }
}

///|
/// Use the last optimization profile's optimum shapes for all batches.
/// A previously generated TensorRT cache can be supplied in place of data.
pub fn calibration(
  feed? : CalibrationFeed,
  cache? : Bytes,
  algorithm~ : String = "IInt8EntropyCalibrator2",
  quantile? : Double,
  regression_cutoff? : Double,
) -> Calibration raise @mtc.InputError {
  guard algorithm
    is ("IInt8EntropyCalibrator2"
    | "IInt8MinMaxCalibrator"
    | "IInt8EntropyCalibrator"
    | "IInt8LegacyCalibrator") else {
    raise @mtc.InvalidInput("unsupported calibration base class: \{algorithm}")
  }
  guard (quantile is None && regression_cutoff is None) ||
    algorithm == "IInt8LegacyCalibrator" else {
    raise @mtc.InvalidInput(
      "quantile and regression cutoff require IInt8LegacyCalibrator",
    )
  }
  let quantile = quantile.unwrap_or(0.5)
  let regression_cutoff = regression_cutoff.unwrap_or(0.5)
  guard quantile > 0.0 &&
    quantile <= 1.0 &&
    regression_cutoff > 0.0 &&
    regression_cutoff <= 1.0 else {
    raise @mtc.InvalidInput("expected calibration parameters in (0, 1]")
  }
  let (inputs, buffers) : (Array[CalibrationInput], FixedArray[Bytes]) = match
    (feed, cache) {
    (Some(data), None) if !data.inputs.is_empty() =>
      (
        data.inputs[:].to_owned(),
        FixedArray::makei(data.buffers.length(), i => data.buffers[i]),
      )
    (None, Some(bytes)) if bytes.has_prefix(b"TRT-") || bytes.has_prefix(b"0 ") =>
      ([], [bytes])
    _ =>
      raise @mtc.InvalidInput(
        "provide either calibration data or a TensorRT calibration cache",
      )
  }
  { algorithm, quantile, regression_cutoff, inputs, buffers, }
}

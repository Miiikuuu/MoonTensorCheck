// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/trt/algorithm_selector.py. Preserve the
// exact integer tokens and inspect saved tactics even without a CUDA device.

///|
/// A signed integer kept exact across JSON and all MoonBit targets.
#derive(Eq)
pub struct Integer {
  value : Int64
}

///|
pub impl @json.FromJson for Integer with fn from_json(json, path) {
  guard json is Number(_, repr=Some(text)) else {
    raise path.error("expected a signed integer token")
  }
  let value = @string.parse_int64(text) catch {
    _ => raise path.error("invalid signed 64-bit integer")
  }
  { value, }
}

///|
pub impl ToJson for Integer with fn to_json(self) {
  Json::number(self.value.to_double(), repr=self.value.to_string())
}

///|
/// Tensor layout metadata attached to one algorithm choice.
#derive(Eq, FromJson)
pub struct TensorInfo {
  dtype : String
  strides : Array[Integer]
  vectorized_dim : Int32?
  components_per_element : Int32?
  polygraphy_class : String
}

///|
pub impl ToJson for TensorInfo with fn to_json(self) {
  fn nullable(n : Int32?) -> Json {
    if n is Some(value) {
      @json.to_json(value)
    } else {
      Json::null()
    }
  }
  {
    "dtype": @json.to_json(self.dtype),
    "strides": @json.to_json(self.strides),
    "vectorized_dim": nullable(self.vectorized_dim),
    "components_per_element": nullable(self.components_per_element),
    "polygraphy_class": @json.to_json(self.polygraphy_class),
  }
}

///|
/// One TensorRT algorithm choice. Equality includes every tensor layout.
#derive(Eq, ToJson, FromJson)
pub struct Algorithm {
  implementation : Integer
  tactic : Integer
  inputs : Array[TensorInfo]
  outputs : Array[TensorInfo]
  polygraphy_class : String
}

///|
/// Layer name to algorithm mapping in the upstream TacticReplayData format.
#derive(ToJson, FromJson)
pub struct Replay {
  replay : Map[String, Algorithm]
  polygraphy_class : String
}

///|
/// Decode a Polygraphy tactic replay without importing TensorRT.
pub fn parse(text : String) -> Replay raise @mtc.InputError {
  let replay : Replay = @json.from_json(
    @json.parse(text, preserve_number_repr=true, reject_duplicate_keys=true),
  ) catch {
    e => raise @mtc.InvalidInput("invalid tactic replay: \{e}")
  }
  guard replay.polygraphy_class == "TacticReplayData" else {
    raise @mtc.InvalidInput("expected TacticReplayData")
  }
  for name, algo in replay.replay {
    guard !name.is_blank() && algo.polygraphy_class == "Algorithm" else {
      raise @mtc.InvalidInput("invalid algorithm for \{name}")
    }
    for ports in [algo.inputs, algo.outputs] {
      for port in ports {
        guard port.polygraphy_class == "TensorInfo" &&
          port.dtype.has_prefix("DataType.") &&
          port.dtype.length() > 9 else {
          raise @mtc.InvalidInput("invalid tensor metadata for \{name}")
        }
      }
    }
  }
  replay
}

///|
/// Return distinct failing algorithms that were never seen in a passing
/// replay for the same layer. Preserve file and layer order.
pub fn difference(
  good : ArrayView[Replay],
  bad : ArrayView[Replay],
) -> Map[String, Array[Algorithm]] {
  let seen : Map[String, Array[Algorithm]] = Map([])
  for record in good {
    for name, algo in record.replay {
      if !seen.contains(name) {
        seen[name] = []
      }
      if !seen[name].contains(algo) {
        seen[name].push(algo)
      }
    }
  }
  let result : Map[String, Array[Algorithm]] = Map([])
  for record in bad {
    for name, algo in record.replay {
      if seen.get(name) is Some(past) && past.contains(algo) {
        continue
      }
      if !result.contains(name) {
        result[name] = []
      }
      if !result[name].contains(algo) {
        result[name].push(algo)
      }
    }
  }
  result
}

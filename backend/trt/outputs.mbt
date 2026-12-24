// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/trt/loader.py ModifyNetworkOutputs.
// Keep user choices immutable until the native parser exposes live tensors.

///|
/// Selection performed on a parsed TensorRT network before optimization.
#derive(ToJson)
struct OutputSelection {
  all : Bool
  names : ReadOnlyArray[String]
  layer_types : ReadOnlyArray[String]
  exclude : ReadOnlyArray[String]
}

///|
/// Select layer outputs by names or patterns, or by TensorRT layer type.
/// A single "*" or ["mark", "all"] requests eligible layer outputs.
/// With exclusions alone, keep the original outputs except for those
/// excluded. Names and types are mutually exclusive.
pub fn select_outputs(
  names~ : ArrayView[String] = [],
  layer_types~ : ArrayView[String] = [],
  exclude~ : ArrayView[String] = [],
) -> OutputSelection raise @mtc.InputError {
  guard names.is_empty() || layer_types.is_empty() else {
    raise @mtc.InvalidInput("choose TensorRT outputs by name or by layer type")
  }
  guard !names.is_empty() || !layer_types.is_empty() || !exclude.is_empty() else {
    raise @mtc.InvalidInput("empty TensorRT output selection")
  }
  for group in [names, layer_types, exclude] {
    for entry in group {
      valid_name(entry)
    }
  }
  let all = names is (["*"] | ["mark", "all"])
  {
    all,
    names: if all {
      []
    } else {
      ReadOnlyArray::from_array(names.to_owned())
    },
    layer_types: ReadOnlyArray::from_array(layer_types.map(x => x.to_upper())),
    exclude: ReadOnlyArray::from_array(exclude.to_owned()),
  }
}

///|
// Older API-compatible modules cannot acknowledge a selection. Never
// return an engine or graph that silently kept its original outputs.
fn verify_selection(
  result : Json,
  outputs : OutputSelection?,
) -> Unit raise @mtc.InputError {
  if outputs is Some(_) {
    guard result is Object(fields) &&
      fields.get("selected_outputs") is Some(Array(names)) &&
      !names.is_empty() &&
      names.iter().all(item => item is String(name) && !name.is_empty()) else {
      raise @mtc.InvalidInput(
        "missing TensorRT output selection, rebuild the optional module",
      )
    }
  }
}

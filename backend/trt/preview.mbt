// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy CreateConfig. Keep an omitted list distinct from
// an explicitly empty list. PROFILE_SHARING_0806 is fixed in TensorRT 10.

///|
fn preview_names(
  names : ReadOnlyArray[String],
) -> ReadOnlyArray[String] raise @mtc.InputError {
  let enabled = Map([])
  for name in names {
    let key = name.to_upper()
    guard key
      is ("ALIASED_PLUGIN_IO_10_03"
      | "RUNTIME_ACTIVATION_RESIZE_10_10"
      | "MULTIDEVICE_RUNTIME_10_16") else {
      raise @mtc.InvalidInput(
        "unknown or fixed TensorRT preview feature: \{name}",
      )
    }
    enabled[key] = true
  }
  ReadOnlyArray::from_array(enabled.keys().to_array())
}

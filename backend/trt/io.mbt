// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy SetTensorDatatypes and SetTensorFormats.
// Resolve names after output selection, when the parser knows all I/O ports.

///|
/// Immutable network input/output constraints for the TensorRT builder.
#derive(ToJson)
struct IOConstraints {
  datatypes : Map[String, String]
  formats : Map[String, ReadOnlyArray[String]]
  all_datatypes : String?
  all_formats : ReadOnlyArray[String]
}

///|
fn io_dtype(value : String) -> String raise @mtc.InputError {
  match value.to_lower() {
    "float" | "fp32" => "float32"
    "half" | "fp16" => "float16"
    "bf16" => "bfloat16"
    "float32"
    | "float16"
    | "bfloat16"
    | "int32"
    | "int64"
    | "bool"
    | "int8"
    | "uint8"
    | "fp8"
    | "int4"
    | "fp4"
    | "e8m0" => value.to_lower()
    _ => raise @mtc.InvalidInput("unknown TensorRT I/O dtype: \{value}")
  }
}

///|
fn io_formats(
  values : ArrayView[String],
) -> ReadOnlyArray[String] raise @mtc.InputError {
  guard !values.is_empty() else {
    raise @mtc.InvalidInput("expected at least one TensorRT tensor format")
  }
  let selected = Map([])
  for input in values {
    let format = input.to_lower()
    guard format
      is ("linear"
      | "chw2"
      | "hwc8"
      | "chw4"
      | "chw16"
      | "chw32"
      | "dhwc8"
      | "cdhw32"
      | "hwc"
      | "dla_linear"
      | "dla_hwc4"
      | "hwc16"
      | "dhwc") else {
      raise @mtc.InvalidInput("unknown TensorRT tensor format: \{input}")
    }
    selected[format] = true
  }
  ReadOnlyArray::from_array(selected.keys().to_array())
}

///|
/// Constrain any subset of the final inputs and outputs or all of them.
/// Type and format choices are independent. A named mapping and a global
/// setting for the same property cannot be used together. Format lists
/// define sets of allowed layouts. The builder chooses the final format.
pub fn io_constraints(
  datatypes~ : Map[String, String] = {},
  formats~ : Map[String, ReadOnlyArray[String]] = {},
  all_datatypes? : String,
  all_formats~ : ArrayView[String] = [],
) -> IOConstraints raise @mtc.InputError {
  guard datatypes.is_empty() || all_datatypes is None else {
    raise @mtc.InvalidInput("choose named or global TensorRT tensor datatypes")
  }
  guard formats.is_empty() || all_formats.is_empty() else {
    raise @mtc.InvalidInput("choose named or global TensorRT tensor formats")
  }
  guard !datatypes.is_empty() ||
    !formats.is_empty() ||
    all_datatypes is Some(_) ||
    !all_formats.is_empty() else {
    raise @mtc.InvalidInput("empty TensorRT I/O constraints")
  }
  let types = Map([])
  for name, value in datatypes {
    valid_name(name)
    types[name] = io_dtype(value)
  }
  let allowed = Map([])
  for name, values in formats {
    valid_name(name)
    allowed[name] = io_formats(values[:])
  }
  {
    datatypes: types,
    formats: allowed,
    all_datatypes: match all_datatypes {
      Some(dtype) => Some(io_dtype(dtype))
      None => None
    },
    all_formats: if all_formats.is_empty() {
      []
    } else {
      io_formats(all_formats)
    },
  }
}

///|
fn verify_io(result : Json, io : IOConstraints?) -> Unit raise @mtc.InputError {
  if io is Some(_) {
    guard result is Object(fields) &&
      fields.get("io_constraints") is Some(Object(applied)) &&
      applied.get("datatypes") is Some(Object(types)) &&
      applied.get("formats") is Some(Object(formats)) &&
      (!types.is_empty() || !formats.is_empty()) else {
      raise @mtc.InvalidInput(
        "missing TensorRT I/O constraints, rebuild the optional module",
      )
    }
  }
}

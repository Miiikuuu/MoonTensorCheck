// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy common/struct.py. Keep the input order, both
// bounds and shared dimension names in an immutable metadata object.

///|
/// A nonnegative extent, an independent dynamic dimension, or a named
/// dynamic extent shared by all occurrences of the same symbol.
#derive(Eq, Debug)
pub(all) enum Dimension {
  Fixed(Int32)
  Dynamic
  Symbol(String)
}

///|
pub impl ToJson for Dimension with fn to_json(self) {
  match self {
    Fixed(n) => @json.to_json(n)
    Dynamic => @json.to_json(-1)
    Symbol(name) => Json::string(name)
  }
}

///|
/// A typed tensor specification. Bounds, when present, cover every axis.
#derive(ToJson)
pub(all) struct TensorSpec {
  name : String
  dtype : String
  shape : ReadOnlyArray[Dimension]
  min_shape : ReadOnlyArray[Int32]?
  max_shape : ReadOnlyArray[Int32]?
  docstring : String?
}

///|
/// Ordered input metadata with validated bounds, names and dtypes.
#derive(ToJson)
pub struct TensorMetadata {
  inputs : ReadOnlyArray[TensorSpec]
}

///|
/// Build one specification for use with metadata. Scalars use an empty shape.
pub fn spec(
  name : String,
  dtype : String,
  shape : ArrayView[Dimension],
  min_shape? : ReadOnlyArray[Int32],
  max_shape? : ReadOnlyArray[Int32],
  docstring? : String,
) -> TensorSpec {
  {
    name,
    dtype,
    shape: ReadOnlyArray::from_array(shape),
    min_shape,
    max_shape,
    docstring,
  }
}

///|
/// Construct ordered metadata. Check shared symbols even when their shape
/// constraints are spread over several inputs.
pub fn metadata(
  inputs : ArrayView[TensorSpec],
) -> TensorMetadata raise @comparator.InputError {
  guard !inputs.is_empty() else {
    raise @comparator.InvalidInput("input metadata cannot be empty")
  }
  let names = Map([])
  for item in inputs {
    let name = item.name
    guard !name.is_blank() && !names.contains(name) else {
      raise @comparator.InvalidInput("blank or duplicate input name: \{name}")
    }
    names[name] = true
    guard @datatype.DataType::parse(item.dtype) is Some(_) else {
      raise @comparator.InvalidInput(
        "\{name}: unsupported input dtype \{item.dtype}",
      )
    }
    for shape in [item.min_shape, item.max_shape] {
      if shape is Some(dims) {
        guard dims.length() == item.shape.length() && dims.all(n => n >= 0) else {
          raise @comparator.InvalidInput("\{name}: invalid shape bounds")
        }
      }
    }
    for i, dim in item.shape {
      let (lo, hi) = item.bounds(i)
      guard lo <= hi else {
        raise @comparator.InvalidInput("\{name}: inverted bounds on axis \{i}")
      }
      match dim {
        Fixed(n) if n < 0 ||
          (item.min_shape is Some(_) && lo != n) ||
          (item.max_shape is Some(_) && hi != n) =>
          raise @comparator.InvalidInput(
            "\{name}: invalid fixed dimension or bounds on axis \{i}",
          )
        Symbol(symbol) if symbol.is_blank() =>
          raise @comparator.InvalidInput("\{name}: empty dimension symbol")
        _ => ()
      }
    }
  }
  let result : TensorMetadata = { inputs: ReadOnlyArray::from_array(inputs), }
  ignore(result.symbols(Map([])))
  result
}

///|
/// Infer static metadata from validated model inputs in their original order.
pub fn from_feed_dict(tensors : @comparator.Tensors) -> TensorMetadata {
  let entries = tensors
    .tensors()
    .map(t => TensorSpec::{
      name: t.name,
      dtype: t.dtype,
      shape: t.shape.map(n => Fixed(n)),
      min_shape: None,
      max_shape: None,
      docstring: None,
    })
  { inputs: ReadOnlyArray::from_array(entries), }
}

///|
/// Check exact names, shapes, shared dimensions and dtypes for one feed.
pub fn TensorMetadata::check(
  self : TensorMetadata,
  tensors : @comparator.Tensors,
) -> Unit raise @comparator.InputError {
  let shapes = Map([])
  for spec in self.inputs {
    guard tensors.get(spec.name) is Some(t) else {
      raise @comparator.InvalidInput("missing input \{spec.name}")
    }
    guard t.dtype == spec.dtype else {
      raise @comparator.InvalidInput(
        "\{spec.name}: expected \{spec.dtype}, got \{t.dtype}",
      )
    }
    shapes[spec.name] = t.shape
  }
  for t in tensors.tensors() {
    guard shapes.contains(t.name) else {
      raise @comparator.InvalidInput("unexpected input \{t.name}")
    }
  }
  ignore(self.resolve(shapes~))
}

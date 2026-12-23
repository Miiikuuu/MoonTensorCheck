// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy DataLoaderCache and coerce_feed_dict. Inputs are
// immutable. Renaming, casting and layout changes are explicit.

///|
/// Replay input sets by index without regenerating or mutating tensor data.
struct DataLoaderCache {
  rows : ReadOnlyArray[@comparator.Tensors]
}

///|
/// Cache a sample sequence or the outputs of one selected runner.
pub fn input_cache(
  data : Dataset,
  runner? : Int32,
) -> DataLoaderCache raise @comparator.InputError {
  { rows: data.samples(runner?), }
}

///|
/// Number of cached iterations.
pub fn DataLoaderCache::length(self : DataLoaderCache) -> Int32 {
  self.rows.length()
}

///|
/// Retrieve a feed by index, optionally validating the runner contract.
pub fn DataLoaderCache::sample(
  self : DataLoaderCache,
  index : Int32,
  metadata? : @common.TensorMetadata,
) -> @comparator.Tensors raise @comparator.InputError {
  guard index >= 0 && index < self.rows.length() else {
    raise @comparator.InvalidInput("cached iteration \{index} is out of bounds")
  }
  let row = self.rows[index]
  if metadata is Some(spec) {
    spec.check(row)
  }
  row
}

///|
/// Prepare a new cache for another runner without changing the original.
/// A source is consumed exactly once. Mapping keys name the target inputs.
pub fn DataLoaderCache::adapt(
  self : DataLoaderCache,
  metadata : @common.TensorMetadata,
  mapping? : Map[String, String],
  permutations? : Map[String, ReadOnlyArray[Int32]],
  cast? : Bool,
  reshape? : Bool,
) -> DataLoaderCache raise @comparator.InputError {
  let rows = self.rows.mapi((i, row) => {
    coerce_inputs(row, metadata, mapping?, permutations?, cast?, reshape?) catch {
      @comparator.InvalidInput(msg) =>
        raise @comparator.InvalidInput("iteration \{i}: \{msg}")
    }
  })
  { rows, }
}

///|
/// Access the cached inputs as an immutable dataset.
pub fn DataLoaderCache::inputs(self : DataLoaderCache) -> Dataset {
  Inputs(self.rows)
}

///|
/// Validate a single feed, applying requested transforms in this order:
/// map target to source, permute axes, reshape, cast, check the full feed.
pub fn coerce_inputs(
  row : @comparator.Tensors,
  metadata : @common.TensorMetadata,
  mapping~ : Map[String, String] = Map([]),
  permutations~ : Map[String, ReadOnlyArray[Int32]] = Map([]),
  cast~ : Bool = false,
  reshape~ : Bool = false,
) -> @comparator.Tensors raise @comparator.InputError {
  let sources = Map([])
  let targets = Map([])
  let tensors = []
  for item in metadata.inputs {
    let name = item.name
    let key = mapping.get(name).unwrap_or(name)
    guard row.get(key) is Some(source) && !sources.contains(key) else {
      raise @comparator.InvalidInput("\{name}: missing or reused source \{key}")
    }
    sources[key] = true
    targets[name] = true
    let ordered = if permutations.get(name) is Some(axes) {
      transpose(source, axes)
    } else {
      source
    }
    let shape = if reshape {
      target_shape(item, ordered)
    } else {
      ordered.shape
    }
    let data = if cast && ordered.dtype != item.dtype {
      cast_values(ordered, item.dtype)
    } else {
      ordered.data
    }
    tensors.push(@comparator.Tensor::{
      name,
      shape,
      data,
      dtype: if cast {
        item.dtype
      } else {
        ordered.dtype
      },
    })
  }
  for keys in [mapping.keys(), permutations.keys()] {
    for name in keys {
      guard targets.contains(name) else {
        raise @comparator.InvalidInput("unknown target input \{name}")
      }
    }
  }
  for source in row.tensors() {
    guard sources.contains(source.name) else {
      raise @comparator.InvalidInput("unused source input \{source.name}")
    }
  }
  let result = if tensors.is_empty() {
    @comparator.empty_feed()
  } else {
    @comparator.from_tensors(tensors)
  }
  metadata.check(result)
  result
}

///|
fn cast_values(
  tensor : @comparator.Tensor,
  dtype : String,
) -> ReadOnlyArray[Double] raise @comparator.InputError {
  let kind = @datatype.DataType::parse(dtype).unwrap()
  tensor.data.mapi((i, x) => {
    let rounded = kind.round_float(x)
    guard kind.accepts(x) && (!x.is_finite() || rounded.is_finite()) else {
      raise @comparator.InvalidInput(
        "\{tensor.name}: cannot cast element \{i} to \{dtype}",
      )
    }
    rounded
  })
}

///|
fn target_shape(
  item : @common.TensorSpec,
  tensor : @comparator.Tensor,
) -> ReadOnlyArray[Int32] raise @comparator.InputError {
  let mut matches = item.shape.length() == tensor.shape.length()
  let mut unknowns = 0
  let dims = []
  for i, dim in item.shape {
    match dim {
      Fixed(n) => {
        dims.push(n)
        matches = matches && tensor.shape[i] == n
      }
      _ => {
        dims.push(1)
        unknowns += 1
      }
    }
  }
  if matches {
    return tensor.shape
  }
  let size = @comparator.element_count(
    item.name,
    ReadOnlyArray::from_array(dims),
  )
  let total = tensor.data.length()
  if unknowns == 0 && size == total {
    return ReadOnlyArray::from_array(dims)
  }
  guard unknowns == 1 && size > 0 && total % size == 0 else {
    raise @comparator.InvalidInput(
      "\{item.name}: incompatible or ambiguous reshape",
    )
  }
  item.shape.mapi((i, dim) => {
    if dim is Fixed(_) {
      dims[i]
    } else {
      total / size
    }
  })
}

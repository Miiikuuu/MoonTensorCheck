// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy comparator/data_loader.py. Resolve the complete
// input plan up front, then seed each iteration independently.

///|
priv struct Feed {
  name : String
  dtype : @datatype.DataType
  shape : ReadOnlyArray[Int32]
  count : Int32
  low : Double
  high : Double
  constant : ReadOnlyArray[Double]?
}

///|
/// Select how the seeded CPU random stream is converted into input values.
/// Both algorithms run in MoonBit. Torch reproduces the CPU sampler used
/// by Polygraphy 0.53.6 with PyTorch 2.16, including unit-range floats.
pub(all) enum SamplingBackend {
  Numpy
  Torch
}

///|
/// A deterministic, random-access sequence of synthetic input sets.
struct DataLoader {
  feeds : Array[Feed]
  seed : UInt32
  iterations : Int32
  backend : SamplingBackend
}

///|
/// Configure synthetic inputs. Each name can use either a custom range
/// or constant data. Bounds are inclusive for integers. Numpy scales
/// floating samples to their bounds. Torch draws floats in [0, 1).
pub fn data_loader(
  metadata : @common.TensorMetadata,
  backend~ : SamplingBackend = Numpy,
  seed~ : UInt32 = 1U,
  iterations~ : Int32 = 1,
  val_range~ : (Double, Double) = (0.0, 1.0),
  ranges~ : Map[String, (Double, Double)] = Map([]),
  constants~ : Map[String, ReadOnlyArray[Double]] = Map([]),
  dimensions? : Map[String, Int32],
  shapes? : Map[String, ReadOnlyArray[Int32]],
) -> DataLoader raise @comparator.InputError {
  guard iterations > 0 &&
    seed <= 0xffffffffU - (iterations - 1).reinterpret_as_uint() else {
    raise @comparator.InvalidInput("invalid iteration count or seed overflow")
  }
  let resolved = metadata.resolve(shapes?, dimensions?)
  for name, _ in ranges {
    guard resolved.contains(name) && !constants.contains(name) else {
      raise @comparator.InvalidInput(
        "\{name}: unknown input or range conflicts with constant data",
      )
    }
  }
  for name, _ in constants {
    guard resolved.contains(name) else {
      raise @comparator.InvalidInput("\{name}: unknown constant input")
    }
  }
  let feeds = []
  for item in metadata.inputs {
    let name = item.name
    let shape = resolved[name]
    let dtype = @datatype.DataType::parse(item.dtype).unwrap()
    let count = @comparator.element_count(name, shape)
    let (low, high) = ranges.get(name).unwrap_or(val_range)
    let constant = constants.get(name)
    if constant is Some(values) {
      guard values.length() == count && values.all(x => dtype.accepts(x)) else {
        raise @comparator.InvalidInput(
          "\{name}: expected \{count} constant \{item.dtype} values",
        )
      }
    } else {
      guard low.is_finite() &&
        high.is_finite() &&
        low <= high &&
        (high - low).is_finite() &&
        dtype.accepts(low) &&
        dtype.accepts(high) else {
        raise @comparator.InvalidInput(
          "\{name}: invalid \{item.dtype} range [\{low}, \{high}]",
        )
      }
    }
    feeds.push(Feed::{ name, dtype, shape, count, low, high, constant, })
  }
  { feeds, seed, iterations, backend, }
}

///|
/// Number of input sets available.
pub fn DataLoader::length(self : DataLoader) -> Int32 {
  self.iterations
}

///|
/// Generate a feed by its zero-based iteration index. Reading another
/// iteration first or changing the execution order cannot affect it.
pub fn DataLoader::sample(
  self : DataLoader,
  index : Int32,
) -> @comparator.Tensors raise @comparator.InputError {
  guard index >= 0 && index < self.iterations else {
    raise @comparator.InvalidInput("input iteration \{index} is out of bounds")
  }
  if self.feeds.is_empty() {
    return @comparator.empty_feed()
  }
  let rng = Sampler::new(self.seed + index.reinterpret_as_uint())
  let tensors = self.feeds.map(f => {
    let data = if f.constant is Some(values) {
      values.map(x => f.dtype.round_float(x))
    } else if self.backend is Torch {
      rng.torch_values(f.count, f.dtype, f.low, f.high)
    } else if f.dtype is F64 {
      let scale = f.high - f.low
      ReadOnlyArray::makei(f.count, _ => rng.uniform() * scale + f.low)
    } else if f.dtype.is_floating() {
      let scale = f.high - f.low
      ReadOnlyArray::makei(f.count, _ => {
        f.dtype.round_float(rng.uniform() * scale + f.low)
      })
    } else {
      rng.integers(f.count, f.dtype, f.low, f.high)
    }
    @comparator.Tensor::{
      name: f.name,
      dtype: f.dtype.name(),
      shape: f.shape,
      data,
    }
  })
  @comparator.from_tensors(tensors)
}

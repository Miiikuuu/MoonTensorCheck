// SPDX-License-Identifier: Apache-2.0

///|
/// Reusable, immutable snapshots of a model's input sequence.
struct DataLoaderCache {
  inner : @data.DataLoaderCache
}

///|
/// Use an input dataset or the outputs of a single runner for replay.
pub fn input_cache(
  data : Dataset,
  runner? : Int32,
) -> DataLoaderCache raise InputError {
  let inner = @data.input_cache(data, runner?) catch {
    e => raise input_error(e)
  }
  { inner, }
}

///|
/// Number of available samples.
pub fn DataLoaderCache::length(self : DataLoaderCache) -> Int32 {
  self.inner.length()
}

///|
/// Retrieve an original input set or check it against a runner contract.
pub fn DataLoaderCache::sample(
  self : DataLoaderCache,
  index : Int32,
  metadata? : TensorMetadata,
) -> Tensors raise InputError {
  self.inner.sample(index, metadata?) catch {
    e => raise input_error(e)
  }
}

///|
/// Adapt a cached sequence using explicit target-to-source mappings,
/// permutations, reshape rules and type conversions.
pub fn DataLoaderCache::adapt(
  self : DataLoaderCache,
  metadata : TensorMetadata,
  mapping? : Map[String, String],
  permutations? : Map[String, ReadOnlyArray[Int32]],
  cast? : Bool,
  reshape? : Bool,
) -> DataLoaderCache raise InputError {
  let inner = self.inner.adapt(
    metadata,
    mapping?,
    permutations?,
    cast?,
    reshape?,
  ) catch {
    e => raise input_error(e)
  }
  { inner, }
}

///|
/// Access all samples for serialization or reuse.
pub fn DataLoaderCache::inputs(self : DataLoaderCache) -> Dataset {
  self.inner.inputs()
}

///|
/// Apply an explicit input conversion to one sample without modifying it.
pub fn coerce_inputs(
  row : Tensors,
  metadata : TensorMetadata,
  mapping? : Map[String, String],
  permutations? : Map[String, ReadOnlyArray[Int32]],
  cast? : Bool,
  reshape? : Bool,
) -> Tensors raise InputError {
  @data.coerce_inputs(row, metadata, mapping?, permutations?, cast?, reshape?) catch {
    e => raise input_error(e)
  }
}

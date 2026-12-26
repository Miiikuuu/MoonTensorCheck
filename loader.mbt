// SPDX-License-Identifier: Apache-2.0

///|
pub using @data {type SamplingBackend}

///|
/// Reproducible synthetic inputs for deterministic model comparisons.
struct DataLoader {
  inner : @data.DataLoader
}

///|
/// Prepare input shapes, types and value ranges for every iteration.
/// Use constants to supply fixed inputs such as a reshape target.
/// Numpy (the default) uses scaled random samples. Torch follows
/// Polygraphy 0.53.6's PyTorch CPU draws, including [0, 1) for floats.
pub fn data_loader(
  metadata : TensorMetadata,
  backend? : SamplingBackend,
  seed? : UInt32,
  iterations? : Int32,
  val_range? : (Double, Double),
  ranges? : Map[String, (Double, Double)],
  constants? : Map[String, ReadOnlyArray[Double]],
  dimensions? : Map[String, Int32],
  shapes? : Map[String, ReadOnlyArray[Int32]],
) -> DataLoader raise InputError {
  let inner = @data.data_loader(
    metadata,
    backend?,
    seed?,
    iterations?,
    val_range?,
    ranges?,
    constants?,
    dimensions?,
    shapes?,
  ) catch {
    e => raise input_error(e)
  }
  { inner, }
}

///|
/// Number of available samples.
pub fn DataLoader::length(self : DataLoader) -> Int32 {
  self.inner.length()
}

///|
/// Generate one input set by its zero-based index.
pub fn DataLoader::sample(
  self : DataLoader,
  index : Int32,
) -> Tensors raise InputError {
  self.inner.sample(index) catch {
    e => raise input_error(e)
  }
}

///|
/// Materialize all samples as a dataset. For large sequences use sample.
pub fn DataLoader::inputs(self : DataLoader) -> Dataset raise InputError {
  Inputs(ReadOnlyArray::makei(self.length(), i => self.sample(i)))
}

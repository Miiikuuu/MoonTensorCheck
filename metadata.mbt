// SPDX-License-Identifier: Apache-2.0

///|
/// Metadata for ordered model feeds, including named and bounded dimensions.
pub using @common {
  type TensorMetadata,
  type TensorSpec,
  type Dimension,
  spec,
  from_feed_dict,
}

///|
/// Construct validated metadata from ordered input specifications.
/// An empty contract describes a model without external inputs.
pub fn metadata(
  inputs : ArrayView[TensorSpec],
) -> TensorMetadata raise InputError {
  @common.metadata(inputs) catch {
    e => raise input_error(e)
  }
}

///|
/// Parse a model input metadata document.
pub fn parse_metadata(text : String) -> TensorMetadata raise InputError {
  @tensor_json.parse_metadata(text) catch {
    e => raise input_error(e)
  }
}

///|
/// Resolve all dynamic extents and check explicit shape constraints.
pub fn resolve_shapes(
  metadata : TensorMetadata,
  shapes? : Map[String, ReadOnlyArray[Int32]],
  dimensions? : Map[String, Int32],
) -> Map[String, ReadOnlyArray[Int32]] raise InputError {
  metadata.resolve(shapes?, dimensions?) catch {
    e => raise input_error(e)
  }
}

///|
/// Check names, dtypes, ranks, fixed extents, bounds and shared symbols.
pub fn check_inputs(
  metadata : TensorMetadata,
  inputs : Tensors,
) -> Unit raise InputError {
  metadata.check(inputs) catch {
    e => raise input_error(e)
  }
}

// SPDX-License-Identifier: Apache-2.0

///|
#derive(FromJson)
priv struct MetadataDocument {
  inputs : Array[RawSpec]
}

///|
#derive(FromJson)
priv struct RawSpec {
  name : String
  dtype : String
  shape : Array[Json]
  min_shape : Array[Int32]?
  max_shape : Array[Int32]?
  docstring : String?
}

///|
/// Decode fixed nonnegative dimensions, dynamic -1 or null dimensions and
/// shared symbols. Preserve optional bounds and input documentation.
pub fn parse_metadata(
  text : String,
) -> @common.TensorMetadata raise @comparator.InputError {
  let document : MetadataDocument = @core_json.from_json(
    @core_json.parse(text, reject_duplicate_keys=true),
  ) catch {
    e => raise @comparator.InvalidInput("invalid metadata: \{e}")
  }
  let specs = document.inputs.map(item => {
    let shape : Array[@common.Dimension] = item.shape.map(dim => {
      match dim {
        Null => Dynamic
        String(name) => Symbol(name)
        Number(n, ..) if n == -1 => Dynamic
        Number(n, ..) if n >= 0 && n <= 2147483647.0 && n == n.trunc() =>
          Fixed(n.to_int())
        _ =>
          raise @comparator.InvalidInput(
            "\{item.name}: invalid dimension \{dim.stringify()}",
          )
      }
    })
    @common.spec(
      item.name,
      item.dtype,
      shape,
      min_shape?=item.min_shape.map(s => ReadOnlyArray::from_array(s)),
      max_shape?=item.max_shape.map(s => ReadOnlyArray::from_array(s)),
      docstring?=item.docstring,
    )
  })
  @common.metadata(specs)
}

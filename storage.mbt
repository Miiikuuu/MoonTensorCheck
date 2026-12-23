// SPDX-License-Identifier: Apache-2.0

///|
/// Serialize a tensor in its declared dtype, little endian and row-major.
pub fn tensor_bytes(tensor : Tensor) -> Bytes raise InputError {
  @common.pack(tensor) catch {
    e => raise input_error(e)
  }
}

///|
/// Read one tensor from a tightly packed buffer with explicit metadata.
pub fn tensor_from_bytes(
  data : BytesView,
  name~ : String,
  shape~ : ReadOnlyArray[Int32],
  dtype~ : DataType,
  big_endian? : Bool,
  column_major? : Bool,
) -> Tensor raise InputError {
  guard !name.is_blank() else { raise InvalidInput("blank tensor name") }
  @common.unpack(data, name~, shape~, dtype~, big_endian?, column_major?) catch {
    e => raise input_error(e)
  }
}

///|
/// A little-endian, row-major tensor that retains its original storage type.
/// Packets may contain all raw integer bit patterns. Converting to Tensor
/// also checks representability as Double.
pub struct PackedTensor {
  name : String
  dtype : DataType
  shape : ReadOnlyArray[Int32]
  data : Bytes
}

///|
/// Validate a dense payload without decoding or copying its contents.
pub fn PackedTensor::new(
  data : Bytes,
  name~ : String,
  dtype~ : DataType,
  shape~ : ReadOnlyArray[Int32],
) -> PackedTensor raise InputError {
  guard !name.is_blank() else { raise InvalidInput("blank tensor name") }
  let count = @comparator.element_count(name, shape) catch {
    e => raise input_error(e)
  }
  let size = dtype.itemsize()
  guard data.length() % size == 0 && data.length() / size == count else {
    raise InvalidInput(
      "\{name}: tensor payload length does not match dtype and shape",
    )
  }
  { name, dtype, shape, data, }
}

///|
/// Pack one comparison tensor, rounding to its declared storage precision.
pub fn PackedTensor::from_tensor(
  tensor : Tensor,
) -> PackedTensor raise InputError {
  let data = tensor_bytes(tensor)
  {
    name: tensor.name,
    dtype: DataType::parse(tensor.dtype).unwrap(),
    shape: tensor.shape,
    data,
  }
}

///|
/// Materialize comparison values when the caller needs a numeric report.
pub fn PackedTensor::unpack(self : PackedTensor) -> Tensor raise InputError {
  tensor_from_bytes(
    self.data,
    name=self.name,
    shape=self.shape,
    dtype=self.dtype,
  )
}

///|
/// Validate and order a packed feed by model input name. All shapes are
/// resolved together to enforce symbolic dimensions shared across inputs.
pub fn check_packed_inputs(
  metadata : TensorMetadata,
  inputs : ArrayView[PackedTensor],
) -> Array[PackedTensor] raise InputError {
  let named = Map([])
  let shapes = Map([])
  for item in inputs {
    guard !named.contains(item.name) else {
      raise InvalidInput("duplicate input: \{item.name}")
    }
    named[item.name] = item
    shapes[item.name] = item.shape
  }
  let ordered = []
  for spec in metadata.inputs {
    guard named.get(spec.name) is Some(input) else {
      raise InvalidInput("missing input: \{spec.name}")
    }
    guard input.dtype.name() == spec.dtype else {
      raise InvalidInput(
        "\{spec.name}: expected \{spec.dtype}, got \{input.dtype.name()}",
      )
    }
    ordered.push(input)
  }
  ignore(resolve_shapes(metadata, shapes~))
  ordered
}

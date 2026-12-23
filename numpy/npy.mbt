// SPDX-License-Identifier: Apache-2.0

///|
/// Decode a numeric NPY v1, v2 or v3 array. Standalone files do not store
/// a name. The default "array" lets two differently named files match.
pub fn load_npy(
  bytes : BytesView,
  name~ : String = "array",
) -> @comparator.Tensors raise @comparator.InputError {
  @comparator.from_tensors([decode_array(bytes, name)])
}

///|
fn decode_array(
  bytes : BytesView,
  name : String,
) -> @comparator.Tensor raise @comparator.InputError {
  let (header, payload) = header_and_data(bytes)
  @common.unpack(
    payload,
    name~,
    shape=header.shape,
    dtype=header.dtype,
    column_major=header.fortran,
    big_endian=header.big_endian,
  )
}

///|
/// Write a C-contiguous, little-endian NPY v1 file using the declared dtype.
/// IEEE conversions round float data to the storage precision.
pub fn save_npy(
  tensor : @comparator.Tensor,
) -> Bytes raise @comparator.InputError {
  encode_array(tensor)
}

///|
fn encode_array(
  tensor : @comparator.Tensor,
) -> Bytes raise @comparator.InputError {
  guard @datatype.DataType::parse(tensor.dtype) is Some(dtype) else {
    raise @comparator.InvalidInput("unsupported NumPy dtype \{tensor.dtype}")
  }
  guard tensor.shape.length() <= MAX_RANK else {
    raise @comparator.InvalidInput("NPY supports at most \{MAX_RANK} axes")
  }
  let code = match dtype {
    Boolean => "|b1"
    I8 => "|i1"
    I16 => "<i2"
    I32 => "<i4"
    I64 => "<i8"
    U8 => "|u1"
    U16 => "<u2"
    U32 => "<u4"
    U64 => "<u8"
    F16 => "<f2"
    F32 => "<f4"
    F64 => "<f8"
    BF16 =>
      raise @comparator.InvalidInput(
        "bfloat16 has no portable NumPy descriptor",
      )
  }
  let shape = StringBuilder()
  for dim in tensor.shape {
    shape.write_string("\{dim}, ")
  }
  let header = "{'descr': '\{code}', 'fortran_order': False, 'shape': (\{shape.to_string()}), }"
  let padding = (64 - (10 + header.length() + 1) % 64) % 64
  let length = header.length() + padding + 1
  guard tensor.data.length() <=
    (@int.MAX_VALUE - 10 - length) / dtype.itemsize() else {
    raise @comparator.InvalidInput("NPY output exceeds byte limit")
  }
  let out = @buffer.Buffer(
    capacity=10 + length + tensor.data.length() * dtype.itemsize(),
  )
  out.write_bytesview(b"\x93NUMPY\x01\x00")
  out.write_uint16_le(length.to_uint16())
  out.write_string_utf8(header)
  out.write_string_utf8(" ".repeat(padding))
  out.write_byte(b'\n')
  @common.write_payload(out, tensor)
  out.to_bytes()
}

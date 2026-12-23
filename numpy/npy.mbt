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
  let shape = header.shape
  let count = @comparator.element_count(name, shape)
  let size = header.dtype.itemsize()
  guard payload.length() % size == 0 && payload.length() / size == count else {
    raise @comparator.InvalidInput(
      "\{name}: NPY payload length does not match dtype and shape",
    )
  }
  let transpose = header.fortran && shape.length() > 1
  // The size check above proves i * itemsize is in range. Keep byte order,
  // strides and dtype dispatch out of the common contiguous floating loops.
  let data = match (header.dtype, transpose, header.big_endian) {
    (F64, false, false) =>
      ReadOnlyArray::makei(count, i => {
        guard payload[i * 8:] is [u64le(bits), ..] else {
          abort("checked float64 payload")
        }
        bits.reinterpret_as_double()
      })
    (F32, false, false) =>
      ReadOnlyArray::makei(count, i => {
        guard payload[i * 4:] is [u32le(bits), ..] else {
          abort("checked float32 payload")
        }
        Float::reinterpret_from_uint(bits).to_double()
      })
    (F16, false, false) =>
      ReadOnlyArray::makei(count, i => {
        guard payload[i * 2:] is [u16le(bits), ..] else {
          abort("checked float16 payload")
        }
        @datatype.decode_float16(bits.to_uint16())
      })
    _ =>
      ReadOnlyArray::makei(count, i => {
        let source = if transpose { fortran_index(i, shape) } else { i }
        read_number(header.dtype, payload[source * size:], header.big_endian)
      })
  }
  { name, shape, dtype: header.dtype.name(), data, }
}

///|
/// Map a C-order output position to a column-major input offset.
fn fortran_index(position : Int32, shape : ReadOnlyArray[Int32]) -> Int32 {
  let mut rest = position
  let mut source = 0
  for i = shape.length() - 1; i >= 0; i = i - 1 {
    source = source * shape[i] + rest % shape[i]
    rest /= shape[i]
  }
  source
}

///|
#inline
fn read_number(
  dtype : @datatype.DataType,
  data : BytesView,
  big : Bool,
) -> Double raise @comparator.InputError {
  match dtype {
    Boolean => if data[0] == 0 { 0.0 } else { 1.0 }
    U8 => data[0].to_int().to_double()
    I8 => (data[0].to_int() << 24 >> 24).to_double()
    U16 | I16 | F16 => {
      let bits = match data {
        [u16be(x), ..] if big => x
        [u16le(x), ..] => x
        _ => raise @comparator.InvalidInput("truncated 16-bit value")
      }
      match dtype {
        F16 => @datatype.decode_float16(bits.to_uint16())
        I16 => (bits.reinterpret_as_int() << 16 >> 16).to_double()
        _ => bits.reinterpret_as_int().to_double()
      }
    }
    U32 | I32 | F32 => {
      let bits = match data {
        [u32be(x), ..] if big => x
        [u32le(x), ..] => x
        _ => raise @comparator.InvalidInput("truncated 32-bit value")
      }
      match dtype {
        F32 => Float::reinterpret_from_uint(bits).to_double()
        I32 => bits.reinterpret_as_int().to_double()
        _ => bits.to_double()
      }
    }
    U64 | I64 | F64 => {
      let bits = match data {
        [u64be(x), ..] if big => x
        [u64le(x), ..] => x
        _ => raise @comparator.InvalidInput("truncated 64-bit value")
      }
      match dtype {
        F64 => bits.reinterpret_as_double()
        I64 => bits.reinterpret_as_int64().to_double()
        _ => bits.to_double()
      }
    }
    BF16 =>
      raise @comparator.InvalidInput(
        "bfloat16 has no portable NumPy descriptor",
      )
  }
}

///|
/// Write a C-contiguous, little-endian NPY v1 file using the declared dtype.
/// IEEE conversions round float data to the storage precision.
pub fn save_npy(
  tensor : @comparator.Tensor,
) -> Bytes raise @comparator.InputError {
  ignore(@comparator.from_tensors([tensor]))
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
  for x in tensor.data {
    match dtype {
      Boolean | I8 | U8 => out.write_byte(x.to_int().to_byte())
      I16 | U16 => out.write_uint16_le(x.to_int().to_uint16())
      I32 => out.write_int_le(x.to_int())
      U32 => out.write_uint_le(x.to_uint())
      I64 | U64 => out.write_int64_le(x.to_int64())
      F16 => out.write_uint16_le(@datatype.encode_float16(x))
      F32 => out.write_float_le(Float::from_double(x))
      F64 => out.write_double_le(x)
      BF16 => raise @comparator.InvalidInput("unsupported bfloat16")
    }
  }
  out.to_bytes()
}

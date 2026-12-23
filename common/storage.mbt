// SPDX-License-Identifier: Apache-2.0

///|
/// Decode a typed, tightly packed numeric tensor. The default byte order
/// is little endian and the last dimension is contiguous.
pub fn unpack(
  payload : BytesView,
  name~ : String,
  dtype~ : @datatype.DataType,
  shape~ : ReadOnlyArray[Int32],
  column_major~ : Bool = false,
  big_endian~ : Bool = false,
) -> @comparator.Tensor raise @comparator.InputError {
  let count = @comparator.element_count(name, shape)
  let size = dtype.itemsize()
  guard payload.length() % size == 0 && payload.length() / size == count else {
    raise @comparator.InvalidInput(
      "\{name}: tensor payload length does not match dtype and shape",
    )
  }
  let transpose = column_major && shape.length() > 1
  // The size check above proves i * itemsize is in range. Keep byte order,
  // strides and dtype dispatch out of the common contiguous floating loops.
  let data = match (dtype, transpose, big_endian) {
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
        read_number(dtype, payload[source * size:], big_endian)
      })
  }
  if !dtype.is_floating() && !data.all(x => dtype.accepts(x)) {
    raise @comparator.InvalidInput("\{name}: integer data exceeds exact range")
  }
  { name, shape, dtype: dtype.name(), data, }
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
    U16 | I16 | F16 | BF16 => {
      let bits = match data {
        [u16be(x), ..] if big => x
        [u16le(x), ..] => x
        _ => raise @comparator.InvalidInput("truncated 16-bit value")
      }
      match dtype {
        F16 => @datatype.decode_float16(bits.to_uint16())
        BF16 => Float::reinterpret_from_uint(bits << 16).to_double()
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
  }
}

///|
/// Append a validated tensor to a little-endian, row-major byte buffer.
pub fn write_payload(
  out : @buffer.Buffer,
  tensor : @comparator.Tensor,
) -> Unit raise @comparator.InputError {
  ignore(@comparator.from_tensors([tensor]))
  let dtype = @datatype.DataType::parse(tensor.dtype).unwrap()
  guard tensor.data.length() <=
    (@int.MAX_VALUE - out.length()) / dtype.itemsize() else {
    raise @comparator.InvalidInput("tensor exceeds byte limit")
  }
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
      BF16 => {
        let rounded = Float::from_double(dtype.round_float(x)).reinterpret_as_uint()
        out.write_uint16_le((rounded >> 16).to_uint16())
      }
    }
  }
}

///|
/// Serialize a stand-alone payload with no file header or padding.
pub fn pack(tensor : @comparator.Tensor) -> Bytes raise @comparator.InputError {
  guard @datatype.DataType::parse(tensor.dtype) is Some(dtype) &&
    tensor.data.length() <= @int.MAX_VALUE / dtype.itemsize() else {
    raise @comparator.InvalidInput(
      "invalid dtype or payload exceeds byte limit",
    )
  }
  let out = @buffer.Buffer(capacity=tensor.data.length() * dtype.itemsize())
  write_payload(out, tensor)
  out.to_bytes()
}

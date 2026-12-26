// SPDX-License-Identifier: Apache-2.0

///|
fn Message::tensor_data(
  self : Message,
  info : Weight,
) -> @mtc.PackedTensor raise @mtc.InputError {
  let name = info.name
  guard info.external_data is None && self.number(14) == 0L else {
    raise @mtc.InvalidInput("\{name}: external weights require a data file")
  }
  guard self.one(3) is None else {
    raise @mtc.InvalidInput("\{name}: segmented tensors are not supported")
  }
  guard @mtc.DataType::parse(info.dtype) is Some(dtype) else {
    raise @mtc.InvalidInput("\{name}: unsupported weight type \{info.dtype}")
  }
  let shape = info.shape
  let tag = match dtype {
    F32 => 4
    F64 => 10
    I64 => 7
    U32 | U64 => 11
    _ => 5
  }
  let raw = self.one(9)
  for field in self.fields {
    if field.tag is (4 | 5 | 6 | 7 | 10 | 11) &&
      (field.tag != tag || raw is Some(_)) {
      raise @mtc.InvalidInput("\{name}: incompatible initializer data fields")
    }
  }
  if raw is Some(v) {
    return @mtc.PackedTensor::new(v.blob().to_owned(), name~, shape~, dtype~)
  }
  let out = @buffer.Buffer()
  if dtype is (F32 | F64) {
    for field in self.fields {
      guard field.tag == tag else { continue }
      let data = match field.value {
        Blob(bytes) => bytes
        Bits32(bytes) if dtype == F32 => bytes
        Bits64(bytes) if dtype == F64 => bytes
        _ => raise @mtc.InvalidInput("\{name}: invalid floating point data")
      }
      guard data.length() % dtype.itemsize() == 0 else {
        raise @mtc.InvalidInput("\{name}: truncated floating point data")
      }
      out.write_bytesview(data)
    }
  } else {
    self.each_integer(tag, value => {
      let valid = match dtype {
        I64 | U64 => true
        F16 | BF16 => value >= 0L && value <= 65535L
        _ => dtype.accepts(value.to_double())
      }
      guard valid else {
        raise @mtc.InvalidInput("\{name}: invalid value for \{info.dtype}")
      }
      match dtype.itemsize() {
        1 => out.write_byte(value.to_int().to_byte())
        2 => out.write_uint16_le(value.to_int().to_uint16())
        4 => out.write_int_le(value.to_int())
        _ => out.write_int64_le(value)
      }
    })
  }
  @mtc.PackedTensor::new(out.to_bytes(), name~, dtype~, shape~)
}

///|
/// Read the named dense initializer. Preserve integer bits and handle raw
/// data, packed repeated fields and ordinary protobuf scalar encodings.
pub fn Model::weight(
  self : Model,
  name : String,
) -> @mtc.PackedTensor raise @mtc.InputError {
  for i, info in self.info.initializers {
    if info.name == name {
      let field = self.graph.all(5)[i]
      return field.message().tensor_data(info)
    }
  }
  raise @mtc.InvalidInput("unknown initializer: \{name}")
}

///|
/// Decode every dense initializer in graph order. For large models prefer
/// info() for metadata or weight(name) for one specific payload.
pub fn Model::weights(self : Model) -> Array[@mtc.Tensor] raise @mtc.InputError {
  let fields = self.graph.all(5)
  let results = []
  for i, info in self.info.initializers {
    let tensor = fields[i].message().tensor_data(info)
    results.push(tensor.unpack())
  }
  results
}

///|
// A checked raw initializer can be scanned without copying the model's
// bytes. Convert repeated protobuf scalar fields only on demand.
fn Message::payload(
  self : Message,
  info : Weight,
) -> BytesView raise @mtc.InputError {
  guard self.one(3) is None && info.external_data is None else {
    raise @mtc.InvalidInput("\{info.name}: expected a dense inline initializer")
  }
  guard @mtc.DataType::parse(info.dtype) is Some(_) else {
    raise @mtc.InvalidInput("\{info.name}: unsupported dtype \{info.dtype}")
  }
  if self.one(9) is Some(Blob(data)) {
    check_initializer(self, info)
    return data
  }
  self.tensor_data(info).data[:]
}

///|
fn Message::without_data(self : Message) -> Message {
  {
    fields: self.fields.filter(f => {
      !(f.tag is (3 | 4 | 5 | 6 | 7 | 9 | 10 | 11 | 13 | 14))
    }),
  }
}

///|
fn Message::with_data(self : Message, data : BytesView) -> Value {
  let result = self.without_data()
  result.fields.push({ tag: 9, value: Blob(data), })
  result.nested()
}

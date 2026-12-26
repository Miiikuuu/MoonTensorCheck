// SPDX-License-Identifier: Apache-2.0

///|
// Minimal protobuf wire support for ONNX. Length-delimited fields are views
// into the source model, so graph inspection never copies weight payloads.
// Preserve unknown fields while rebuilding edited messages.
priv enum Value {
  Number(UInt64)
  Bits64(BytesView)
  Blob(BytesView)
  // A materialized child and its encoded size. Payloads stay shared until
  // the root is serialized, including large newly edited initializers.
  Nested(Message, Int32)
  Bits32(BytesView)
}

///|
priv struct Field {
  tag : Int32
  value : Value
}

///|
priv struct Message {
  fields : Array[Field]
}

///|
fn read_varint(
  data : BytesView,
  start : Int32,
) -> (UInt64, Int32) raise @mtc.InputError {
  let mut value = 0UL
  for i in 0..<10 {
    guard i < data.length() - start else {
      raise @mtc.InvalidInput("ONNX: truncated varint")
    }
    let b = data[start + i].to_int()
    guard i != 9 || b < 2 else {
      raise @mtc.InvalidInput("ONNX: varint overflow")
    }
    value = value | ((b & 127).to_uint64() << (i * 7))
    if b < 128 {
      return (value, start + i + 1)
    }
  }
  raise @mtc.InvalidInput("ONNX: invalid varint")
}

///|
fn decode(data : BytesView) -> Message raise @mtc.InputError {
  let fields = []
  let mut pos = 0
  while pos < data.length() {
    let (key, next) = read_varint(data, pos)
    guard key >= 8UL && key <= 0xffff_ffffUL else {
      raise @mtc.InvalidInput("ONNX: invalid field tag at byte \{pos}")
    }
    let tag = (key >> 3).to_int()
    let kind = key.to_int() & 7
    let value = match kind {
      0 => {
        let (number, end) = read_varint(data, next)
        pos = end
        Number(number)
      }
      2 => {
        let (size, payload) = read_varint(data, next)
        guard size <= (data.length() - payload).to_uint64() else {
          raise @mtc.InvalidInput("ONNX: truncated field \{tag} at byte \{pos}")
        }
        pos = payload + size.to_int()
        Blob(data[payload:pos])
      }
      1 | 5 => {
        let length = if kind == 1 { 8 } else { 4 }
        guard data.length() - next >= length else {
          raise @mtc.InvalidInput("ONNX: truncated fixed-width field \{tag}")
        }
        pos = next + length
        if kind == 1 {
          Bits64(data[next:pos])
        } else {
          Bits32(data[next:pos])
        }
      }
      _ =>
        raise @mtc.InvalidInput("ONNX: unsupported protobuf wire type \{kind}")
    }
    fields.push({ tag, value, })
  }
  { fields, }
}

///|
fn write_varint(out : @buffer.Buffer, value : UInt64) -> Unit {
  let mut x = value
  while x >= 128UL {
    out.write_byte((x | 128UL).to_byte())
    x = x >> 7
  }
  out.write_byte(x.to_byte())
}

///|
fn varint_size(n : UInt64) -> Int32 {
  (70 - (n | 1UL).clz()) / 7
}

///|
fn Field::encoded_size(self : Field) -> Int32 {
  let key = varint_size(self.tag.to_uint64() << 3)
  key +
  (match self.value {
    Number(n) => varint_size(n)
    Blob(data) => varint_size(data.length().to_uint64()) + data.length()
    Nested(_, length) => varint_size(length.to_uint64()) + length
    Bits32(_) => 4
    Bits64(_) => 8
  })
}

///|
fn Field::write(self : Field, out : @buffer.Buffer) -> Unit {
  let { tag, value, } = self
  let key = tag.to_uint64() << 3
  match value {
    Number(n) => {
      write_varint(out, key)
      write_varint(out, n)
    }
    Blob(data) => {
      write_varint(out, key | 2UL)
      write_varint(out, data.length().to_uint64())
      out.write_bytesview(data)
    }
    Nested(child, length) => {
      write_varint(out, key | 2UL)
      write_varint(out, length.to_uint64())
      child.write(out)
    }
    Bits32(data) => {
      write_varint(out, key | 5UL)
      out.write_bytesview(data)
    }
    Bits64(data) => {
      write_varint(out, key | 1UL)
      out.write_bytesview(data)
    }
  }
}

///|
fn Message::encoded_size(self : Message) -> Int32 {
  self.fields.fold(init=0, (n, field) => n + field.encoded_size())
}

///|
fn Message::write(self : Message, out : @buffer.Buffer) -> Unit {
  for field in self.fields {
    field.write(out)
  }
}

///|
fn Value::message(self : Value) -> Message raise @mtc.InputError {
  match self {
    Nested(child, _) => child
    _ => decode(self.blob())
  }
}

///|
// Write the edited graph directly into the enclosing ModelProto. The
// header has exactly one graph field, checked when decoding the model.
fn Message::encode_model(self : Message, graph : Message) -> Bytes {
  let length = graph.encoded_size()
  let mut size = 1 + varint_size(length.to_uint64()) + length
  for field in self.fields {
    if field.tag != 7 {
      size += field.encoded_size()
    }
  }
  let out = @buffer.Buffer(capacity=size)
  for field in self.fields {
    if field.tag == 7 {
      out.write_byte(0x3a)
      write_varint(out, length.to_uint64())
      graph.write(out)
    } else {
      field.write(out)
    }
  }
  out.to_bytes()
}

///|
fn Message::one(self : Message, tag : Int32) -> Value? raise @mtc.InputError {
  let mut result = None
  for field in self.fields {
    if field.tag == tag {
      guard result is None else {
        raise @mtc.InvalidInput("ONNX: duplicate singular field \{tag}")
      }
      result = Some(field.value)
    }
  }
  result
}

///|
fn Message::number(self : Message, tag : Int32) -> Int64 raise @mtc.InputError {
  match self.one(tag) {
    Some(Number(n)) => n.reinterpret_as_int64()
    None => 0L
    _ => raise @mtc.InvalidInput("ONNX: expected integer field \{tag}")
  }
}

///|
fn extent(x : Int64) -> Int32 raise @mtc.InputError {
  guard x >= 0L && x <= @int.MAX_VALUE.to_int64() else {
    raise @mtc.InvalidInput("ONNX: expected a nonnegative Int32, found \{x}")
  }
  x.to_int()
}

///|
fn Value::blob(self : Value) -> BytesView raise @mtc.InputError {
  guard self is Blob(bytes) else {
    raise @mtc.InvalidInput("ONNX: expected a length-delimited field")
  }
  bytes
}

///|
fn Value::text(self : Value) -> String raise @mtc.InputError {
  let data = self.blob()
  @utf8.decode(data, ignore_bom=false) catch {
    _ => raise @mtc.InvalidInput("ONNX: invalid UTF-8 string")
  }
}

///|
fn Message::text(self : Message, tag : Int32) -> String raise @mtc.InputError {
  if self.one(tag) is Some(value) {
    value.text()
  } else {
    ""
  }
}

///|
fn Message::all(self : Message, tag : Int32) -> Array[Value] {
  let values = []
  for field in self.fields {
    if field.tag == tag {
      values.push(field.value)
    }
  }
  values
}

///|
fn Message::messages(
  self : Message,
  tag : Int32,
) -> Array[Message] raise @mtc.InputError {
  self.all(tag).map(value => value.message())
}

///|
fn Message::integers(
  self : Message,
  tag : Int32,
) -> Array[Int64] raise @mtc.InputError {
  let result = []
  self.each_integer(tag, n => result.push(n))
  result
}

///|
// A packed field may hold millions of integers. Decode directly into the
// destination so conversion does not allocate a second Int64 array.
fn Message::each_integer(
  self : Message,
  tag : Int32,
  visit : (Int64) -> Unit raise @mtc.InputError,
) -> Unit raise @mtc.InputError {
  for field in self.fields {
    guard field.tag == tag else { continue }
    match field.value {
      Number(n) => visit(n.reinterpret_as_int64())
      Blob(data) => {
        let mut pos = 0
        while pos < data.length() {
          let (n, next) = read_varint(data, pos)
          visit(n.reinterpret_as_int64())
          pos = next
        }
      }
      _ => raise @mtc.InvalidInput("ONNX: invalid packed integer field \{tag}")
    }
  }
}

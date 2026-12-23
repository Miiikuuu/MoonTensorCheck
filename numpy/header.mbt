// SPDX-License-Identifier: Apache-2.0

///|
/// Parse only the numeric subset of NumPy's Python literal header. A
/// structured dtype, object reference or expression is always rejected.
priv struct HeaderReader {
  bytes : BytesView
  mut pos : Int32
}

///|
priv struct Header {
  dtype : @datatype.DataType
  big_endian : Bool
  fortran : Bool
  shape : ReadOnlyArray[Int32]
}

///|
const MAX_HEADER = 1048576

///|
const MAX_RANK = 64

///|
fn invalid_header(msg : String) -> @comparator.InputError {
  @comparator.InvalidInput("invalid NPY header: \{msg}")
}

///|
fn HeaderReader::skip(self : HeaderReader) -> Unit {
  while self.pos < self.bytes.length() &&
        self.bytes[self.pos] is (b' ' | b'\t' | b'\r' | b'\n') {
    self.pos += 1
  }
}

///|
fn HeaderReader::take(self : HeaderReader, b : Byte) -> Bool {
  self.skip()
  if self.pos < self.bytes.length() && self.bytes[self.pos] == b {
    self.pos += 1
    return true
  }
  false
}

///|
fn HeaderReader::expect(
  self : HeaderReader,
  b : Byte,
) -> Unit raise @comparator.InputError {
  guard self.take(b) else {
    raise invalid_header("unexpected token at offset \{self.pos}")
  }
}

///|
fn HeaderReader::quoted(
  self : HeaderReader,
) -> String raise @comparator.InputError {
  self.skip()
  guard self.pos < self.bytes.length() else {
    raise invalid_header("expected quoted string")
  }
  let q = self.bytes[self.pos]
  guard q == b'\'' || q == b'"' else {
    raise invalid_header("expected plain string")
  }
  self.pos += 1
  let start = self.pos
  while self.pos < self.bytes.length() && self.bytes[self.pos] != q {
    let b = self.bytes[self.pos]
    guard b >= 32 && b < 127 && b != b'\\' else {
      raise invalid_header("invalid string literal")
    }
    self.pos += 1
  }
  guard self.pos < self.bytes.length() else {
    raise invalid_header("unfinished string")
  }
  let value = @utf8.decode_lossy(self.bytes[start:self.pos])
  self.pos += 1
  value
}

///|
fn HeaderReader::boolean(
  self : HeaderReader,
) -> Bool raise @comparator.InputError {
  self.skip()
  if self.bytes[self.pos:].has_prefix(b"True") {
    self.pos += 4
    true
  } else if self.bytes[self.pos:].has_prefix(b"False") {
    self.pos += 5
    false
  } else {
    raise invalid_header("fortran_order must be True or False")
  }
}

///|
fn HeaderReader::shape(
  self : HeaderReader,
) -> ReadOnlyArray[Int32] raise @comparator.InputError {
  self.expect(b'(')
  let dims = []
  while !self.take(b')') {
    guard dims.length() < MAX_RANK else {
      raise invalid_header("too many dimensions")
    }
    let start = self.pos
    let mut dim = 0
    while self.pos < self.bytes.length() &&
          self.bytes[self.pos] >= b'0' &&
          self.bytes[self.pos] <= b'9' {
      let digit = self.bytes[self.pos].to_int() - 48
      guard dim <= (@int.MAX_VALUE - digit) / 10 else {
        raise invalid_header("dimension exceeds Int32")
      }
      dim = dim * 10 + digit
      self.pos += 1
    }
    guard self.pos > start else {
      raise invalid_header("expected non-negative dimension")
    }
    dims.push(dim)
    if !self.take(b',') {
      guard dims.length() > 1 else {
        raise invalid_header("a one-dimensional tuple needs a trailing comma")
      }
      self.expect(b')')
      break
    }
  }
  ReadOnlyArray::from_array(dims)
}

///|
fn numpy_dtype(
  descr : String,
) -> (@datatype.DataType, Bool) raise @comparator.InputError {
  guard descr.length() == 3 && descr[:1] is ("<" | ">" | "=" | "|") else {
    raise invalid_header("unsupported dtype \{descr}")
  }
  let dtype : @datatype.DataType = match descr[1:] {
    "b1" => Boolean
    "u1" => U8
    "i1" => I8
    "u2" => U16
    "i2" => I16
    "u4" => U32
    "i4" => I32
    "u8" => U64
    "i8" => I64
    "f2" => F16
    "f4" => F32
    "f8" => F64
    _ => raise invalid_header("unsupported dtype \{descr}")
  }
  guard dtype.itemsize() == 1 || descr[:1] != "|" else {
    raise invalid_header("expected byte order")
  }
  (dtype, descr[:1] == ">")
}

///|
fn HeaderReader::parse(
  self : HeaderReader,
) -> Header raise @comparator.InputError {
  self.expect(b'{')
  let mut descr = None
  let mut order = None
  let mut shape = None
  while !self.take(b'}') {
    let key = self.quoted()
    self.expect(b':')
    match key {
      "descr" if descr is None => descr = Some(self.quoted())
      "fortran_order" if order is None => order = Some(self.boolean())
      "shape" if shape is None => shape = Some(self.shape())
      _ => raise invalid_header("unknown or duplicate field \{key}")
    }
    if !self.take(b',') {
      self.expect(b'}')
      break
    }
  }
  self.skip()
  guard self.pos == self.bytes.length() else {
    raise invalid_header("trailing text")
  }
  guard descr is Some(code) && order is Some(fortran) && shape is Some(dims) else {
    raise invalid_header("expected descr, fortran_order and shape")
  }
  let (dtype, big_endian) = numpy_dtype(code)
  { dtype, big_endian, fortran, shape: dims, }
}

///|
fn header_and_data(
  bytes : BytesView,
) -> (Header, BytesView) raise @comparator.InputError {
  guard bytes.has_prefix(b"\x93NUMPY") else {
    raise invalid_header("missing magic bytes")
  }
  let (size, body) = match bytes[6:] {
    [1, 0, u16le(n), .. rest] => (n.reinterpret_as_int(), rest)
    [2 | 3, 0, u32le(n), .. rest] => (n.reinterpret_as_int(), rest)
    _ => raise invalid_header("truncated or unsupported version")
  }
  guard size > 0 &&
    size <= MAX_HEADER &&
    size <= body.length() &&
    body[size - 1] == b'\n' else {
    raise invalid_header("bad length or missing newline")
  }
  let reader : HeaderReader = { bytes: body[:size], pos: 0, }
  (reader.parse(), body[size:])
}

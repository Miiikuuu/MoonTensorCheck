// SPDX-License-Identifier: Apache-2.0

///|
/// Views borrow the JSON buffer for the lifetime of a single parse. They
/// never escape into a returned tensor or report.
priv enum Payload {
  Text(StringView)
  Binary(BytesView)
}

///|
priv trait Encoded {
  fn unit(Self, Int32) -> Int32
}

///|
impl Encoded for BytesView with fn unit(s, i) {
  s[i].to_int()
}

///|
impl Encoded for StringView with fn unit(s, i) {
  s[i].to_int()
}

///|
let digits64 : ReadOnlyArray[Int32] = ReadOnlyArray::makei(256, code => {
  match code {
    'A'..<='Z' => code - 65
    'a'..<='z' => code - 97 + 26
    '0'..<='9' => code - 48 + 52
    '+' => 62
    '/' => 63
    _ => -1
  }
})

///|
#inline
fn[T : Encoded] digit64(input : T, i : Int32) -> Int32 {
  let code = input.unit(i)
  if code >= 256 {
    -1
  } else {
    digits64[code]
  }
}

///|
/// Decode the canonical padded ASCII form emitted by np.save wrappers.
/// A partial quartet or a noncanonical tail uses the regular JSON path.
fn[T : Encoded] unpack(input : T, n : Int32) -> Bytes? {
  guard n >= 4 && n % 4 == 0 else { return None }
  let padding = if input.unit(n - 1) != 61 {
    0
  } else if input.unit(n - 2) == 61 {
    2
  } else {
    1
  }
  let length = n / 4 * 3 - padding
  let out = FixedArray::make(length, b'\x00')
  for i = 0, j = 0; i < n - 4; i = i + 4, j = j + 3 {
    let a = digit64(input, i)
    let b = digit64(input, i + 1)
    let c = digit64(input, i + 2)
    let d = digit64(input, i + 3)
    guard (a | b | c | d) >= 0 else { return None }
    out[j] = ((a << 2) | (b >> 4)).to_byte()
    out[j + 1] = ((b << 4) | (c >> 2)).to_byte()
    out[j + 2] = ((c << 6) | d).to_byte()
  }
  let a = digit64(input, n - 4)
  let b = digit64(input, n - 3)
  let c = if padding == 2 { 0 } else { digit64(input, n - 2) }
  let d = if padding == 0 { digit64(input, n - 1) } else { 0 }
  guard (a | b | c | d) >= 0 &&
    (padding != 2 || (b & 15) == 0) &&
    (padding != 1 || (c & 3) == 0) else {
    return None
  }
  let j = length - 3 + padding
  out[j] = ((a << 2) | (b >> 4)).to_byte()
  if padding < 2 {
    out[j + 1] = ((b << 4) | (c >> 2)).to_byte()
  }
  if padding == 0 {
    out[j + 2] = ((c << 6) | d).to_byte()
  }
  Some(Bytes::from_array(out[:]))
}

///|
fn Payload::decode(self : Payload) -> Bytes raise @comparator.InputError {
  let decoded = match self {
    Text(s) => unpack(s, s.length())
    Binary(s) => unpack(s, s.length())
  }
  guard decoded is Some(bytes) else {
    raise @comparator.InvalidInput("invalid encoded array")
  }
  bytes
}

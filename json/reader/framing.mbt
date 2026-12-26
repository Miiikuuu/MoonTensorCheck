// SPDX-License-Identifier: Apache-2.0

///|
// The two run formats have the same object depth for a single iteration:
//   {runners: [{name: ..., iterations: [{...}]}]}
//   {lst: [[name, [{...}]]], polygraphy_class: "RunResults"}
// Input lists use depth 1 in a top-level array and depth 2 in {"inputs":[...]}.
// Replace each object at that depth with {}. Index construction succeeds
// only if every row is a placeholder and every span belongs to such a row.
// The normal JSON decoders validate the envelope and each original object.
priv struct Span {
  offset : Int64
  size : Int32
}

///|
priv struct Framer {
  depth : Int32
  stack : Array[Byte]
  metadata : @buffer.Buffer
  spans : Array[Span]
  mut quoted : Bool
  mut escaped : Bool
  mut start : Int64
  mut offset : Int64
}

///|
fn Framer::new(depth~ : Int32 = 4) -> Framer {
  {
    depth,
    stack: [],
    metadata: @buffer.Buffer(),
    spans: [],
    quoted: false,
    escaped: false,
    start: -1L,
    offset: 0L,
  }
}

///|
// A saved NumPy array can be one very long string. Search directly for the
// next quote, then check the parity of backslashes immediately before it.
// A run of backslashes can itself span several chunks.
fn Framer::skip_string(self : Framer, chunk : BytesView) -> Int32 {
  let mut cursor = 0
  while cursor < chunk.length() {
    let end = match chunk[cursor:].find(b"\"") {
      Some(n) => cursor + n
      None => chunk.length()
    }
    let mut start = end
    while start > cursor && chunk[start - 1] == b'\\' {
      start -= 1
    }
    let odd = (end - start) % 2 == 1
    let escaped = if start == cursor && self.escaped { !odd } else { odd }
    if end == chunk.length() {
      self.escaped = escaped
      return end
    }
    self.escaped = false
    cursor = end + 1
    if !escaped {
      self.quoted = false
      break
    }
  }
  cursor
}

///|
// Work on bytes, including when a UTF-8 character, a backslash escape or
// the braces of an empty object are split across two input blocks.
fn Framer::feed(self : Framer, chunk : BytesView) -> Unit raise @mtc.InputError {
  let mut cursor = 0
  let mut copy_from = 0
  while cursor < chunk.length() {
    if self.quoted {
      cursor += self.skip_string(chunk[cursor:])
      continue
    }
    let byte = chunk[cursor]
    match byte {
      b'"' => self.quoted = true
      b'{' | b'[' => {
        if byte == b'{' &&
          self.stack.length() == self.depth &&
          self.stack[self.depth - 1] == b'[' {
          self.metadata.write_bytesview(chunk[copy_from:cursor + 1])
          self.start = self.offset + cursor.to_int64()
        }
        self.stack.push(byte)
      }
      b'}' | b']' => {
        let opening = if byte == b'}' { b'{' } else { b'[' }
        guard self.stack.pop() == Some(opening) else {
          raise @mtc.InvalidInput("mismatched JSON delimiter")
        }
        if self.stack.length() == self.depth && self.start >= 0L {
          let length = self.offset + cursor.to_int64() + 1L - self.start
          guard length <= @int.MAX_VALUE.to_int64() else {
            raise @mtc.InvalidInput("iteration exceeds the byte limit")
          }
          self.spans.push({ offset: self.start, size: length.to_int(), })
          self.start = -1L
          copy_from = cursor
        }
      }
      _ => ()
    }
    cursor += 1
  }
  if self.start < 0L {
    self.metadata.write_bytesview(chunk[copy_from:])
  }
  self.offset += chunk.length().to_int64()
}

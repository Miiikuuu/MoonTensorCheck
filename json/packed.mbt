// SPDX-License-Identifier: Apache-2.0

///|
/// Parse the structural JSON without allocating a second copy of every
/// Base64 payload. Only accept plain array keys and unescaped data. Validate
/// metadata, directory order and array count before using the result.
fn packed_runs(text : String) -> @comparator.RunResults? {
  let mut scanner = @lexbuf.StringScanner(text)
  let meta = StringBuilder()
  let chunks = []
  let mut start = 0
  while scanner.cursor < text.length() {
    lexscan scanner with longest {
      re"^\"array\"[ \t\r\n]*:[ \t\r\n]*\"" => {
        let pos = scanner.cursor
        guard text[pos:].find("\"") is Some(n) && n > 0 else { return None }
        meta.write_view(text[start:pos])
        chunks.push(Payload::Text(text[pos:pos + n]))
        start = pos + n
        scanner = @lexbuf.StringScanner(text, cursor=start + 1)
      }
      re"^\"[^\"\\]*\"" => ()
      re"^\"([^\"\\]|\\.)*\"[ \t\r\n]*[,}\]]" => ()
      re"^[^\"]+" => ()
      _ => return None
    }
  }
  guard !chunks.is_empty() else { return None }
  meta.write_view(text[start:])
  decode_packed(meta.to_string(), chunks)
}

///|
fn decode_packed(
  metadata : String,
  chunks : Array[Payload],
) -> @comparator.RunResults? {
  let value = @core_json.parse(metadata, reject_duplicate_keys=true) catch {
    _ => return None
  }
  let buffers = chunks.iter()
  let runs = decode_poly_runs(value, buffers~) catch { _ => return None }
  guard buffers.next() is None else { return None }
  Some(runs)
}

///|
/// Skip Base64 bodies before converting UTF-8 metadata to a MoonBit string.
fn packed_fields(input : BytesView) -> (String, Array[Payload])? {
  let mut scanner = @lexbuf.BytesScanner(input)
  let meta = @buffer.Buffer()
  let chunks = []
  let mut start = 0
  while scanner.cursor < input.length() {
    lexscan scanner with longest {
      reb"^\"array\"[ \t\r\n]*:[ \t\r\n]*\"" => {
        let pos = scanner.cursor
        guard input[pos:].find(b"\"") is Some(n) && n > 0 else { return None }
        meta.write_bytesview(input[start:pos])
        chunks.push(Payload::Binary(input[pos:pos + n]))
        start = pos + n
        scanner = @lexbuf.BytesScanner(input, cursor=start + 1)
      }
      reb"^\"[^\"\\]*\"" => ()
      reb"^\"([^\"\\]|\\.)*\"[ \t\r\n]*[,}\]]" => ()
      reb"^[^\"]+" => ()
      _ => return None
    }
  }
  guard !chunks.is_empty() else { return None }
  meta.write_bytesview(input[start:])
  let metadata = @utf8.decode(meta.to_bytes()) catch { _ => return None }
  Some((metadata, chunks))
}

///|
fn packed_bytes(input : BytesView) -> @comparator.RunResults? {
  guard packed_fields(input) is Some((metadata, chunks)) else { return None }
  decode_packed(metadata, chunks)
}

///|
/// Read a UTF-8 run document. Large NumPy payloads can be decoded in
/// place without an intermediate UTF-16 copy of the entire document.
pub fn parse_runs_bytes(
  input : BytesView,
) -> @comparator.RunResults raise @comparator.InputError {
  if input.length() >= 4096 &&
    input[:256].find(b"\"lst\"") is Some(_) &&
    packed_bytes(input) is Some(runs) {
    return runs
  }
  let text = @utf8.decode(input) catch {
    _ => raise @comparator.InvalidInput("expected UTF-8 run document")
  }
  parse_runs(text)
}

// SPDX-License-Identifier: Apache-2.0

///|
// Validate the complete mapping and consume encoded payloads exactly once.
// Escaped keys, unusual records and empty inputs use the regular decoder.
fn packed_feed(input : BytesView) -> @comparator.Tensors? {
  guard input.length() >= 4096 && input[:1024].find(b"\"array\"") is Some(_) else {
    return None
  }
  let scanner = @lexbuf.BytesScanner(input)
  lexscan scanner with longest {
    reb"^[ \t\r\n]*[{][ \t\r\n]*\"(inputs|runners|tensors|lst)\"[ \t\r\n]*:[ \t\r\n]*\[" =>
      return None
    reb"^[ \t\r\n]*[{]" => ()
    _ => return None
  }
  guard packed_fields(input) is Some((metadata, chunks)) else { return None }
  let value = @core_json.parse(metadata, reject_duplicate_keys=true) catch {
    _ => return None
  }
  guard value is Object(fields) else { return None }
  let buffers = chunks.iter()
  let result = decode_outputs(fields, buffers~) catch { _ => return None }
  guard buffers.next() is None else { return None }
  Some(result)
}

///|
/// Decode a single input mapping from a native or NumPy-backed JSON list.
/// The mapping may be empty for models without inputs.
pub fn parse_feed_bytes(
  input : BytesView,
) -> @comparator.Tensors raise @comparator.InputError {
  if packed_feed(input) is Some(row) {
    return row
  }
  let text = @utf8.decode(input) catch {
    _ => raise @comparator.InvalidInput("expected UTF-8 input mapping")
  }
  if text.length() >= 4096 && dense_tensors(text) is Some(values) {
    return @comparator.from_tensors(values)
  }
  let value = @core_json.parse(text, reject_duplicate_keys=true) catch {
    e => raise @comparator.InvalidInput("invalid input mapping: \{e}")
  }
  decode_input(value)
}

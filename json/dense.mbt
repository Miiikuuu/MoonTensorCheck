// SPDX-License-Identifier: Apache-2.0

///|
/// Remove only validated flat data runs, leaving an empty array at each
/// position. The regular decoder still checks the entire object structure,
/// metadata, duplicate keys and shapes. Decline escaped keys and extra data
/// fields so the buffers map one-to-one to tensors in document order.
fn dense_fields(text : String) -> (String, Array[ReadOnlyArray[Double]])? {
  let scanner = @lexbuf.StringScanner(text)
  let metadata = StringBuilder()
  let buffers : Array[ReadOnlyArray[Double]] = []
  let mut start = 0
  while scanner.cursor < text.length() {
    lexscan scanner with longest {
      re"^\"data\"[ \t\r\n]*:[ \t\r\n]*\[" => {
        metadata.write_view(text[start:scanner.cursor])
        guard dense_values(scanner) is Some(data) else { return None }
        buffers.push(data)
        start = scanner.cursor - 1
      }
      re"^\"[^\"\\]*\"" => ()
      // Escaped values (including Unicode tensor names) are safe to leave
      // untouched. Only accept escapes if a value delimiter follows the
      // closing quote. Escaped keys can spell "data" and must fall back.
      re"^\"([^\"\\]|\\.)*\"[ \t\r\n]*[,}\]]" => ()
      re"^[^\"]+" => ()
      _ => return None
    }
  }
  guard !buffers.is_empty() else { return None }
  metadata.write_view(text[start:])
  Some((metadata.to_string(), buffers))
}

///|
fn dense_tensors(text : String) -> Array[@comparator.Tensor]? {
  guard dense_fields(text) is Some((metadata, buffers)) else { return None }
  let doc = document(metadata) catch { _ => return None }
  doc.attach(buffers)
}

///|
fn Document::attach(
  doc : Document,
  buffers : Array[ReadOnlyArray[Double]],
) -> Array[@comparator.Tensor]? {
  guard doc.tensors.length() == buffers.length() &&
    doc.tensors.iter().all(t => t.data.is_empty()) else {
    return None
  }
  Some(doc.tensors.mapi((i, raw) => raw.with_data(buffers[i])))
}

///|
/// The general number parser accepts extensions such as underscores. Match
/// JSON's complete number syntax and separators before taking its result.
fn dense_values(scanner : @lexbuf.StringScanner) -> ReadOnlyArray[Double]? {
  lexscan scanner {
    re"^[ \t\r\n]*\]" => return Some([])
    _ => ()
  }
  let values = []
  for ;; {
    lexscan scanner {
      re"^[ \t\r\n]*" +
      (re"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+\-]?[0-9]+)?" as number) => {
        let value = decimal_value(number) catch { _ => return None }
        guard value.is_finite() else { return None }
        values.push(value)
      }
      re"^[ \t\r\n]*\"" + (re"[a-zA-Z+\-]+" as s) + re"\"" => {
        guard special_value(s) is Some(value) else { return None }
        values.push(value)
      }
      _ => return None
    }
    lexscan scanner {
      re"^[ \t\r\n]*," => continue
      re"^[ \t\r\n]*\]" => break Some(ReadOnlyArray::from_array(values))
      _ => return None
    }
  }
}

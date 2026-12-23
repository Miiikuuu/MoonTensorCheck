// SPDX-License-Identifier: Apache-2.0

///|
/// Decode a scalar or homogeneous list for an ONNX node. Preserve the
/// original JSON number text when parsing to distinguish integers from
/// floating-point values and retain all Int64 bits.
pub fn attribute_value(value : Json) -> AttributeValue raise @mtc.InputError {
  match value {
    String(s) => Text(s)
    Number(x, repr~) if x.is_finite() =>
      if repr is Some(raw) && !raw.contains_any(chars=".eE") {
        let v = @string.parse_int64(raw) catch {
          _ => raise @mtc.InvalidInput("attribute outside Int64 range: \{raw}")
        }
        Integer(v)
      } else {
        Float32(x)
      }
    Array(items) if !items.is_empty() => {
      let ints = []
      let floats = []
      let text = []
      for item in items {
        match attribute_value(item) {
          Integer(i) => ints.push(i)
          Float32(x) => floats.push(x)
          Text(s) => text.push(s)
          _ => raise @mtc.InvalidInput("nested attribute lists are unsupported")
        }
      }
      let n = items.length()
      if ints.length() == n {
        Integers(ReadOnlyArray::from_array(ints))
      } else if floats.length() == n {
        Floats(ReadOnlyArray::from_array(floats))
      } else if text.length() == n {
        Strings(ReadOnlyArray::from_array(text))
      } else {
        raise @mtc.InvalidInput("use one scalar type per attribute list")
      }
    }
    _ =>
      raise @mtc.InvalidInput(
        "expected a string, number or homogeneous attribute list",
      )
  }
}

// SPDX-License-Identifier: Apache-2.0

///|
/// Detect a tensor document, input sequence or run matrix. Polygraphy
/// ndarray dictionaries are accepted in addition to the native schema.
pub fn parse_data(text : String) -> @data.Dataset raise @comparator.InputError {
  if text.length() >= 4096 &&
    text[:256].contains("\"lst\"") &&
    packed_runs(text) is Some(runs) {
    return Runs(runs)
  }
  let value = @core_json.parse(text, reject_duplicate_keys=true) catch {
    e => raise @comparator.InvalidInput("invalid data document: \{e}")
  }
  decode_data(value)
}

///|
fn decode_data(value : Json) -> @data.Dataset raise @comparator.InputError {
  match value {
    Object(fields) if fields.get("runners") is Some(Array(_)) ||
      fields.get("polygraphy_class") is Some(String("RunResults")) =>
      Runs(decode_runs(value))
    Array(items) => {
      guard !items.is_empty() else {
        raise @comparator.InvalidInput("empty input data")
      }
      Inputs(ReadOnlyArray::makei(items.length(), i => decode_input(items[i])))
    }
    Object(fields) if fields.get("inputs") is Some(Array(items)) => {
      guard !items.is_empty() else {
        raise @comparator.InvalidInput("empty input data")
      }
      Inputs(ReadOnlyArray::makei(items.length(), i => decode_input(items[i])))
    }
    _ => Outputs(decode_sample(value))
  }
}

///|
/// Decode a UTF-8 dataset. NumPy-backed run files use the same direct
/// decoding path as parse_runs_bytes.
pub fn parse_data_bytes(
  input : BytesView,
) -> @data.Dataset raise @comparator.InputError {
  if input.length() >= 4096 &&
    input[:256].find(b"\"lst\"") is Some(_) &&
    packed_bytes(input) is Some(runs) {
    return Runs(runs)
  }
  if packed_feed(input) is Some(row) {
    return Outputs(row)
  }
  let text = @utf8.decode(input) catch {
    _ => raise @comparator.InvalidInput("expected UTF-8 dataset")
  }
  parse_data(text)
}

///|
// Only a sequence of input feeds can include an empty mapping.
fn decode_input(
  value : Json,
) -> @comparator.Tensors raise @comparator.InputError {
  if value is Object(fields) &&
    (
      fields.is_empty() ||
      (fields.length() == 1 && fields.get("tensors") is Some(Array([])))
    ) {
    @comparator.empty_feed()
  } else {
    decode_sample(value)
  }
}

///|
fn decode_sample(
  value : Json,
) -> @comparator.Tensors raise @comparator.InputError {
  guard value is Object(fields) else {
    raise @comparator.InvalidInput("expected named tensor values")
  }
  if fields.get("tensors") is Some(Array(_)) {
    let doc : Document = @core_json.from_json(value) catch {
      e => raise @comparator.InvalidInput("invalid tensor document: \{e}")
    }
    doc.decode()
  } else {
    decode_outputs(fields)
  }
}

///|
/// Serialize tensor data using either native JSON or NumPy-backed
/// Polygraphy objects. The latter round each value to its declared dtype.
pub fn data_json(
  dataset : @data.Dataset,
  polygraphy~ : Bool = false,
) -> String raise @comparator.InputError {
  match dataset {
    Runs(runs) =>
      if polygraphy {
        polygraphy_json(runs)
      } else {
        @core_json.to_json(runs).stringify()
      }
    Outputs(values) if values.is_empty() =>
      data_json(Inputs([values]), polygraphy~)
    Outputs(values) =>
      if polygraphy {
        encode_outputs(values, false).stringify()
      } else {
        @core_json.to_json(values).stringify()
      }
    Inputs(values) => {
      guard !values.is_empty() else {
        raise @comparator.InvalidInput("empty input data")
      }
      if polygraphy {
        let rows = []
        for outputs in values {
          rows.push(encode_outputs(outputs, false))
        }
        Json::array(rows).stringify()
      } else {
        let doc : Json = { "inputs": @core_json.to_json(values) }
        doc.stringify()
      }
    }
  }
}

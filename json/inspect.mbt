// SPDX-License-Identifier: Apache-2.0

///|
/// A dataset with tensor values, or saved comparisons with scores only.
pub(all) enum InspectionSource {
  Data(@data.Dataset)
  Accuracy(Array[@comparator.SavedAccuracy])
}

///|
/// Decode once and dispatch on root fields. A feed or tensor can have a
/// name such as "pairs" or "AccuracyResults" without changing the schema.
/// Only saved Polygraphy scores can contain Python's bare IEEE tokens.
pub fn parse_inspection_bytes(
  input : BytesView,
  feed~ : Bool = false,
) -> InspectionSource raise @comparator.InputError {
  if input.length() >= 4096 &&
    input[:256].find(b"\"lst\"") is Some(_) &&
    packed_bytes(input) is Some(runs) {
    return Data(Runs(runs))
  }
  if packed_feed(input) is Some(row) {
    return Data(if feed { Inputs([row]) } else { Outputs(row) })
  }
  let text = @utf8.decode(input) catch {
    _ => raise @comparator.InvalidInput("expected UTF-8 inspection data")
  }
  let value = @core_json.parse(text, reject_duplicate_keys=true) catch {
    e => {
      if text.contains("AccuracyResult") {
        return Accuracy(decode_special_accuracy(text))
      }
      raise @comparator.InvalidInput("invalid inspection document: \{e}")
    }
  }
  if value is Object(fields) {
    if fields.get("polygraphy_class")
      is Some(String("AccuracyResult" | "AccuracyResults")) ||
      (
        fields.get("criteria") is Some(Array(_)) &&
        fields.get("comparisons") is Some(Array(_))
      ) ||
      (
        fields.get("pairs") is Some(Array(_)) &&
        fields.get("aggregation") is Some(String(_))
      ) {
      return Accuracy(decode_accuracy(value))
    }
    if feed &&
      !(fields.get("inputs") is Some(Array(_)) ||
      fields.get("runners") is Some(Array(_)) ||
      fields.get("polygraphy_class") is Some(String("RunResults"))) {
      return Data(Inputs([decode_input(value)]))
    }
  }
  Data(decode_data(value))
}

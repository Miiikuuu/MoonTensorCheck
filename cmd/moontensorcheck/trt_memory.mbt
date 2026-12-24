// SPDX-License-Identifier: Apache-2.0

///|
fn TrtArgs::has_memory_options(self : TrtArgs) -> Bool {
  self.values.contains("--allocation-strategy") ||
  self.values.contains("--debug-tensor-limit") ||
  self.values.contains("--weight-streaming-budget")
}

///|
fn TrtArgs::allocation_strategy(
  self : TrtArgs,
) -> @trt.AllocationStrategy raise @mtc.InputError {
  match self.values.get("--allocation-strategy") {
    None | Some("static") => Static
    Some("profile") => Profile
    Some("runtime") => Runtime
    _ =>
      raise @mtc.InvalidInput(
        "expected --allocation-strategy static, profile or runtime",
      )
  }
}

///|
fn TrtArgs::weight_budget(
  self : TrtArgs,
) -> @trt.WeightBudget? raise @mtc.InputError {
  guard self.values.get("--weight-streaming-budget") is Some(raw) else {
    return None
  }
  match raw {
    "-2" => return Some(Disabled)
    "-1" => return Some(Automatic)
    _ => ()
  }
  let value = raw.to_upper()
  let percent = value.has_suffix("%")
  let scale = if value.has_suffix("K") {
    1024.0
  } else if value.has_suffix("M") {
    1048576.0
  } else if value.has_suffix("G") {
    1073741824.0
  } else {
    1.0
  }
  let digits = if percent || scale != 1.0 || value.has_suffix("B") {
    raw[:raw.length() - 1]
  } else {
    raw[:]
  }
  let number = @string.parse_double(digits) catch {
    _ => raise @mtc.InvalidInput("invalid --weight-streaming-budget: \{raw}")
  }
  if percent {
    return Some(Percent(number))
  }
  let bytes = number * scale
  guard bytes >= 0.0 && bytes <= 9007199254740991.0 else {
    raise @mtc.InvalidInput("weight streaming budget out of range")
  }
  Some(Limit(bytes.to_int64()))
}

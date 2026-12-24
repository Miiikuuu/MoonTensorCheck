// SPDX-License-Identifier: Apache-2.0

///|
fn TrtArgs::diagnostics(
  self : TrtArgs,
) -> @trt.Diagnostics? raise @mtc.InputError {
  let unfused = self.flags.contains("--mark-unfused-tensors-as-debug-tensors")
  let decompose = self.flags.contains("--decomposable-attentions")
  if self.mark_debug.is_empty() && !unfused && !decompose {
    return None
  }
  Some(
    @trt.diagnostics(
      mark_debug=self.mark_debug,
      unfused~,
      decomposable_attentions=decompose,
    ),
  )
}

///|
fn TrtArgs::debug_limit(self : TrtArgs) -> Int32? raise @mtc.InputError {
  guard self.values.get("--debug-tensor-limit") is Some(value) else {
    return None
  }
  let unit = value.to_upper()
  let scale = if unit.has_suffix("K") {
    1024
  } else if unit.has_suffix("M") {
    1048576
  } else if unit.has_suffix("G") {
    1073741824
  } else {
    1
  }
  let text = if scale != 1 || unit.has_suffix("B") {
    value[:value.length() - 1]
  } else {
    value[:]
  }
  let size = @string.parse_int(text) catch {
    _ => raise @mtc.InvalidInput("invalid --debug-tensor-limit: \{value}")
  }
  guard size >= 0 && size <= 2147483647 / scale else {
    raise @mtc.InvalidInput("TensorRT debug tensor limit out of range")
  }
  Some(size * scale)
}

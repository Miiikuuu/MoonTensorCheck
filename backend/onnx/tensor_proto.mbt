// SPDX-License-Identifier: Apache-2.0

///|
/// Decode a standalone ONNX TensorProto with dense, inline numeric data.
/// The embedded name takes precedence. An anonymous tensor uses fallback_name.
/// Retain all integer bits until the caller explicitly unpacks the result.
pub fn load_tensor(
  bytes : BytesView,
  fallback_name~ : String = "array",
) -> @mtc.PackedTensor raise @mtc.InputError {
  let message = decode(bytes)
  guard !message.fields.any(field => field.tag == 13) &&
    message.number(14) == 0L else {
    raise @mtc.InvalidInput("ONNX TensorProto requires inline data")
  }
  let raw = weight_info(message)
  let info = if raw.name.is_empty() {
    { ..raw, name: fallback_name, }
  } else {
    raw
  }
  let tensor = message.tensor_data(info)
  check_tensor_data(tensor)
  tensor
}

///|
// ONNX requires 0 or 1 for raw BOOL data. Other packed formats may allow
// additional nonzero values, so check before any conversion to Double.
fn check_tensor_data(tensor : @mtc.PackedTensor) -> Unit raise @mtc.InputError {
  if tensor.dtype is Boolean {
    for byte in tensor.data {
      guard byte <= 1 else {
        raise @mtc.InvalidInput("invalid ONNX BOOL byte in \{tensor.name}")
      }
    }
  }
}

///|
/// Encode one named tensor in the portable little-endian raw_data form.
/// Reject noncanonical Boolean bytes before writing the payload.
pub fn save_tensor(tensor : @mtc.PackedTensor) -> Bytes raise @mtc.InputError {
  check_tensor_data(tensor)
  let message = tensor_message(tensor)
  let out = @buffer.Buffer(capacity=message.encoded_size())
  message.write(out)
  out.to_bytes()
}

///|
// Use the same field layout for standalone files and folded initializers.
fn tensor_message(tensor : @mtc.PackedTensor) -> Message {
  let message : Message = { fields: [], }
  for dim in tensor.shape {
    message.fields.push({ tag: 1, value: Number(dim.to_uint64()), })
  }
  message.fields.push({
    tag: 2,
    value: Number(tensor.dtype.onnx().to_uint64()),
  })
  message.fields.push({ tag: 8, value: string_value(tensor.name), })
  message.fields.push({ tag: 9, value: Blob(tensor.data[:]), })
  message
}

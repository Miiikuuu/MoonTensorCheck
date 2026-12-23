// SPDX-License-Identifier: Apache-2.0

///|
#derive(FromJson)
priv struct Document {
  tensors : Array[RawTensor]
}

///|
#derive(FromJson)
priv struct RawTensor {
  name : String
  shape : Array[Int32]
  dtype : String
  data : Array[Json]
}

///|
/// Decode one tensor document. Keep the distinction between a numeric
/// overflow and a deliberately exported nonfinite string.
pub fn parse(text : String) -> @comparator.Tensors raise @comparator.InputError {
  if text.length() >= 4096 && dense_tensors(text) is Some(tensors) {
    return @comparator.from_tensors(tensors)
  }
  let doc = document(text)
  doc.decode()
}

///|
fn Document::decode(
  doc : Document,
) -> @comparator.Tensors raise @comparator.InputError {
  @comparator.from_tensors(doc.tensors.map(raw => raw.decode()))
}

///|
fn document(text : String) -> Document raise @comparator.InputError {
  let doc : Document = @core_json.from_json(
    @core_json.parse(text, reject_duplicate_keys=true),
  ) catch {
    e => raise @comparator.InvalidInput("invalid tensor document: \{e}")
  }
  doc
}

///|
fn RawTensor::decode(
  self : RawTensor,
) -> @comparator.Tensor raise @comparator.InputError {
  let data = ReadOnlyArray::makei(self.data.length(), i => {
    match self.data[i] {
      Number(n, ..) if n.is_finite() => n
      String(s) if special_value(s) is Some(value) => value
      _ =>
        raise @comparator.InvalidInput(
          "\{self.name}: invalid data[\{i}] (expected a number, NaN, Inf or -Inf)",
        )
    }
  })
  self.with_data(data)
}

///|
fn special_value(s : StringView) -> Double? {
  match s {
    "NaN" => Some(@double.not_a_number)
    "Inf" | "+Inf" | "Infinity" => Some(@double.infinity)
    "-Inf" | "-Infinity" => Some(@double.neg_infinity)
    _ => None
  }
}

///|
fn RawTensor::with_data(
  self : RawTensor,
  data : ReadOnlyArray[Double],
) -> @comparator.Tensor {
  {
    name: self.name,
    shape: ReadOnlyArray::from_array(self.shape),
    dtype: self.dtype,
    data,
  }
}

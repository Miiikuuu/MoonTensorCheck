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
  let doc : Document = @core_json.from_json(
    @core_json.parse(text, reject_duplicate_keys=true),
  ) catch {
    e => raise @comparator.InvalidInput("invalid tensor document: \{e}")
  }
  let tensors = doc.tensors.map(raw => raw.decode())
  @comparator.from_tensors(tensors)
}

///|
fn RawTensor::decode(
  self : RawTensor,
) -> @comparator.Tensor raise @comparator.InputError {
  let data = ReadOnlyArray::makei(self.data.length(), i => {
    match self.data[i] {
      Number(n, ..) if n.is_finite() => n
      String("NaN") => @double.not_a_number
      String("Inf" | "+Inf" | "Infinity") => @double.infinity
      String("-Inf" | "-Infinity") => @double.neg_infinity
      _ =>
        raise @comparator.InvalidInput(
          "\{self.name}: invalid data[\{i}] (expected a number, NaN, Inf or -Inf)",
        )
    }
  })
  {
    name: self.name,
    shape: ReadOnlyArray::from_array(self.shape),
    dtype: self.dtype,
    data,
  }
}

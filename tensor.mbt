///|
/// Invalid documents and invalid comparison options are distinct from failed comparisons.
pub(all) suberror InputError {
  InvalidInput(String)
}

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
priv struct Tensor {
  shape : Array[Int32]
  dtype : String
  data : Array[Double]
}

///|
/// Validated tensors in document order. The representation is private so
/// callers cannot invalidate the shape and data length invariant.
struct Tensors {
  entries : Map[String, Tensor]
}

///|
fn element_count(name : String, shape : Array[Int32]) -> Int32 raise InputError {
  for d in shape {
    guard d >= 0 else { raise InvalidInput("\{name}: negative dimension \{d}") }
  }
  if shape.contains(0) {
    return 0
  }
  let mut count = 1
  for d in shape {
    guard count <= 2147483647 / d else {
      raise InvalidInput("\{name}: shape product exceeds Int32")
    }
    count = count * d
  }
  count
}

///|
/// Parse one JSON document. Numeric values are already exported samples,
/// so dtype records provenance and does not trigger a second rounding step.
pub fn parse(text : String) -> Tensors raise InputError {
  let doc : Document = @json.from_json(
    @json.parse(text, reject_duplicate_keys=true),
  ) catch {
    e => raise InvalidInput("invalid tensor document: \{e}")
  }
  guard !doc.tensors.is_empty() else { raise InvalidInput("empty tensor list") }
  let entries : Map[String, Tensor] = Map([])
  for raw in doc.tensors {
    let name = raw.name
    guard !name.is_blank() else { raise InvalidInput("blank tensor name") }
    guard !entries.contains(name) else {
      raise InvalidInput("duplicate name: \{name}")
    }
    guard raw.dtype is ("float16" | "bfloat16" | "float32" | "float64") else {
      raise InvalidInput("\{name}: unsupported dtype \{raw.dtype}")
    }
    let size = element_count(name, raw.shape)
    guard raw.data.length() == size else {
      raise InvalidInput(
        "\{name}: expected \{size} values, got \{raw.data.length()}",
      )
    }
    let data = Array(capacity=size)
    for i, value in raw.data {
      let n = match value {
        Number(n, ..) if n.is_finite() => n
        String("NaN") => @double.not_a_number
        String("Inf" | "+Inf" | "Infinity") => @double.infinity
        String("-Inf" | "-Infinity") => @double.neg_infinity
        _ =>
          raise InvalidInput(
            "\{name}: invalid data[\{i}] (expected a number, NaN, Inf or -Inf)",
          )
      }
      data.push(n)
    }
    entries[name] = { shape: raw.shape, dtype: raw.dtype, data, }
  }
  { entries, }
}

// SPDX-License-Identifier: Apache-2.0

///|
/// Invalid tensor inputs or comparison options. A comparison that runs and
/// finds differences returns a report instead of raising this error.
pub(all) suberror InputError {
  InvalidInput(String)
}

///|
/// A named, row-major tensor. Data holds the values as computed by the
/// producer. The dtype describes their origin and does not trigger rounding.
#derive(ToJson)
pub(all) struct Tensor {
  name : String
  shape : ReadOnlyArray[Int32]
  dtype : String
  data : ReadOnlyArray[Double]
}

///|
/// A validated, ordered set of tensors. Only the constructor can populate
/// the private name index. Shapes and data remain immutable after validation.
struct Tensors {
  entries : Map[String, Tensor]
}

///|
/// Return a snapshot in output order. Payloads and shapes are immutable.
pub fn Tensors::tensors(self : Tensors) -> Array[Tensor] {
  self.entries.values().collect()
}

///|
/// Look up an output by its exact, case-sensitive name.
pub fn Tensors::get(self : Tensors, name : String) -> Tensor? {
  self.entries.get(name)
}

///|
/// Encode the same tensor document accepted by the JSON reader.
pub impl ToJson for Tensors with fn to_json(self) {
  { "tensors": @json.to_json(self.tensors()) }
}

///|
/// Build a comparison input from tensors in execution order. Reject empty
/// sets, duplicate or blank names, unsupported dtypes and invalid shapes.
pub fn from_tensors(tensors : ArrayView[Tensor]) -> Tensors raise InputError {
  guard !tensors.is_empty() else { raise InvalidInput("empty tensor list") }
  let entries : Map[String, Tensor] = Map([])
  for tensor in tensors {
    let name = tensor.name
    guard !name.is_blank() else { raise InvalidInput("blank tensor name") }
    guard !entries.contains(name) else {
      raise InvalidInput("duplicate name: \{name}")
    }
    guard tensor.dtype
      is ("float16" | "bfloat16" | "float32" | "float64" | "int32") else {
      raise InvalidInput("\{name}: unsupported dtype \{tensor.dtype}")
    }
    let size = tensor.element_count()
    guard tensor.data.length() == size else {
      raise InvalidInput(
        "\{name}: expected \{size} values, got \{tensor.data.length()}",
      )
    }
    if tensor.dtype == "int32" {
      for i, x in tensor.data {
        guard x >= -2147483648.0 &&
          x <= 2147483647.0 &&
          x.to_int().to_double() == x else {
          raise InvalidInput(
            "\{name}: data[\{i}] must be a signed 32-bit integer",
          )
        }
      }
    }
    entries[name] = tensor
  }
  { entries, }
}

///|
fn Tensor::element_count(self : Tensor) -> Int32 raise InputError {
  // Check every dimension before handling empty tensors. A zero anywhere
  // makes the product zero even when an earlier partial product overflows.
  for d in self.shape {
    guard d >= 0 else {
      raise InvalidInput("\{self.name}: negative dimension \{d}")
    }
  }
  if self.shape.contains(0) {
    return 0
  }
  let mut count = 1
  for d in self.shape {
    guard count <= @int.MAX_VALUE / d else {
      raise InvalidInput("\{self.name}: shape product exceeds Int32")
    }
    count = count * d
  }
  count
}

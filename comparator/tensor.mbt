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
/// Construct the single empty input mapping required by a constant model.
/// Output documents and comparisons still require at least one tensor.
pub fn empty_feed() -> Tensors {
  { entries: Map([]), }
}

///|
/// Whether the mapping represents an input-free model.
pub fn Tensors::is_empty(self : Tensors) -> Bool {
  self.entries.is_empty()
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
    guard @datatype.DataType::parse(tensor.dtype) is Some(dtype) else {
      raise InvalidInput("\{name}: unsupported dtype \{tensor.dtype}")
    }
    let size = element_count(name, tensor.shape)
    guard tensor.data.length() == size else {
      raise InvalidInput(
        "\{name}: expected \{size} values, got \{tensor.data.length()}",
      )
    }
    if !dtype.is_floating() {
      for i, x in tensor.data {
        guard dtype.accepts(x) else {
          raise InvalidInput(
            "\{name}: data[\{i}] is not an exact \{tensor.dtype} value",
          )
        }
      }
    }
    entries[name] = tensor
  }
  { entries, }
}

///|
/// Return the checked element count for a tensor shape before allocation.
pub fn element_count(
  name : String,
  shape : ReadOnlyArray[Int32],
) -> Int32 raise InputError {
  // Check every dimension before handling empty tensors. A zero anywhere
  // makes the product zero even when an earlier partial product overflows.
  for d in shape {
    guard d >= 0 else { raise InvalidInput("\{name}: negative dimension \{d}") }
  }
  if shape.contains(0) {
    return 0
  }
  let mut count = 1
  for d in shape {
    guard count <= @int.MAX_VALUE / d else {
      raise InvalidInput("\{name}: shape product exceeds Int32")
    }
    count = count * d
  }
  count
}

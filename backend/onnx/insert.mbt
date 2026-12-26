// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/surgeon/subtool/insert.py. Split a shared
// input/output value when inserting in place and preserve public port names.

///|
/// Values accepted by the ONNX node builder. Lists have one element type
/// even when empty. The binary format stores floating attributes as FP32.
pub(all) enum AttributeValue {
  Integer(Int64)
  Float32(Double)
  Text(String)
  Integers(ReadOnlyArray[Int64])
  Floats(ReadOnlyArray[Double])
  Strings(ReadOnlyArray[String])
}

///|
fn float_field(x : Double) -> Value raise @mtc.InputError {
  let f = Float::from_double(x)
  guard f.to_double().is_finite() else {
    raise @mtc.InvalidInput("attribute outside finite float32 range")
  }
  let out = @buffer.Buffer(capacity=4)
  out.write_float_le(f)
  Bits32(out.to_bytes()[:])
}

///|
fn make_attribute(
  name : String,
  value : AttributeValue,
) -> Value raise @mtc.InputError {
  guard !name.is_blank() else {
    raise @mtc.InvalidInput("blank attribute name")
  }
  let attr : Message = { fields: [{ tag: 1, value: string_value(name), }], }
  let code = match value {
    Integer(i) => {
      attr.fields.push({ tag: 3, value: Number(i.reinterpret_as_uint64()), })
      2
    }
    Float32(x) => {
      attr.fields.push({ tag: 2, value: float_field(x), })
      1
    }
    Text(s) => {
      attr.fields.push({ tag: 4, value: string_value(s), })
      3
    }
    Integers(items) => {
      for i in items {
        attr.fields.push({ tag: 8, value: Number(i.reinterpret_as_uint64()), })
      }
      7
    }
    Floats(items) => {
      for x in items {
        attr.fields.push({ tag: 7, value: float_field(x), })
      }
      6
    }
    Strings(items) => {
      for s in items {
        attr.fields.push({ tag: 9, value: string_value(s), })
      }
      8
    }
  }
  attr.fields.push({ tag: 20, value: Number(code.to_uint64()), })
  attr.nested()
}

///|
fn make_node(
  op : String,
  inputs : ArrayView[String],
  outputs : ArrayView[String],
  name : String,
  domain : String,
  attributes : Map[String, AttributeValue],
  allow_no_outputs~ : Bool = false,
) -> Value raise @mtc.InputError {
  guard !op.is_blank() && (allow_no_outputs || !outputs.is_empty()) else {
    raise @mtc.InvalidInput("node requires an operator and output names")
  }
  let node : Message = { fields: [], }
  for port in inputs {
    node.fields.push({ tag: 1, value: string_value(port), })
  }
  for port in outputs {
    node.fields.push({ tag: 2, value: string_value(port), })
  }
  node.fields.push({ tag: 3, value: string_value(name), })
  node.fields.push({ tag: 4, value: string_value(op), })
  if !domain.is_empty() {
    node.fields.push({ tag: 7, value: string_value(domain), })
  }
  for key, value in attributes {
    node.fields.push({ tag: 5, value: make_attribute(key, value), })
  }
  node.nested()
}

///|
/// Insert an operator into existing tensor edges and prune disconnected
/// producers. An input also listed as an output inserts a new node between
/// the original tensor and its users. A different output replaces its
/// producer. Reusing an operand multiple times is allowed. Set
/// prepare_inference to invalidate derived shapes and affected element
/// types before running shape inference on the result.
pub fn Model::insert(
  self : Model,
  op : String,
  inputs~ : ArrayView[String],
  outputs~ : ArrayView[String],
  name~ : String = "",
  domain~ : String = "",
  attributes~ : Map[String, AttributeValue] = Map([]),
  prepare_inference~ : Bool = false,
) -> Model raise @mtc.InputError {
  let symbols = self.names()
  ensure_known(outputs, symbols)
  guard self.info.opsets.any(s => s.domain == domain) else {
    raise @mtc.InvalidInput("operator domain '\{domain}' is not imported")
  }
  guard name.is_empty() || !self.info.nodes.any(n => n.name == name) else {
    raise @mtc.InvalidInput("duplicate inserted node name: \{name}")
  }
  for input in inputs {
    guard input.is_empty() || symbols.contains(input) else {
      raise @mtc.InvalidInput("unknown input to \{op}: \{input}")
    }
  }
  // Validate top-level inputs before reserving local subgraph names.
  let deps = self.dependencies(reserved=symbols)
  let new_inputs = inputs.to_owned()
  let new_outputs = outputs.to_owned()
  let read_map = Map([])
  let write_map = Map([])
  for i, output in outputs {
    let shared = inputs.contains(output)
    if shared && !self.info.outputs.any(p => p.name == output) {
      let fresh = fresh_name(symbols, output + "__inserted")
      new_outputs[i] = fresh
      read_map[output] = fresh
    } else {
      guard deps.producer.contains(output) else {
        raise @mtc.InvalidInput(
          "cannot replace an input or initializer '\{output}'",
        )
      }
      let fresh = fresh_name(symbols, output + "__original")
      write_map[output] = fresh
      if shared {
        for j, input in inputs {
          if input == output {
            new_inputs[j] = fresh
          }
        }
      }
    }
  }
  let raw = self.graph.all(1)
  for i, n in self.info.nodes {
    if !read_map.is_empty() &&
      n.attributes.any(a => a.kind is ("graph" | "graphs")) {
      for capture in hidden_inputs(raw[i].message(), 0) {
        guard !read_map.contains(capture) else {
          raise @mtc.InvalidInput(
            "cannot rewire captured tensor '\{capture}' inside a subgraph",
          )
        }
      }
    }
    if n.inputs.any(x => read_map.contains(x)) {
      raw[i] = renamed_node(raw[i], 1, read_map)
    }
    if n.outputs.any(x => write_map.contains(x)) {
      raw[i] = renamed_node(raw[i], 2, write_map)
    }
  }
  raw.push(make_node(op, new_inputs, new_outputs, name, domain, attributes))
  let edited = self
    .edit_graph(self.graph.replacing(1, raw))
    .extract()
    .toposort()
  if prepare_inference {
    // A split edge may have a fresh name. Its original producer still
    // has the original type, so invalidate only the new side of the split.
    edited.clear_inferred_shapes(changed_types=new_outputs)
  } else {
    edited
  }
}

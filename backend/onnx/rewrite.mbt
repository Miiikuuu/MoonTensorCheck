// SPDX-License-Identifier: Apache-2.0

///|
/// One typed node to add in a batch rewrite. Empty optional inputs retain
/// their ONNX position. Attribute arrays preserve their ONNX scalar types.
pub(all) struct NodeSpec {
  op : String
  name : String
  domain : String
  inputs : Array[String]
  outputs : Array[String]
  attributes : Map[String, AttributeValue]
}

///|
fn update_attributes(
  node : Value,
  overrides : Map[String, AttributeValue],
) -> Value raise @mtc.InputError {
  let message = node.message()
  let attrs = []
  for old in message.all(5) {
    if !overrides.contains(old.message().text(1)) {
      attrs.push(old)
    }
  }
  for key, value in overrides {
    attrs.push(make_attribute(key, value))
  }
  message.replacing(5, attrs).nested()
}

///|
/// Apply a set of top-level edits together and return a sorted graph.
/// Renames and attribute changes affect retained nodes only. Added nodes
/// use the final tensor names. An output must still be defined. Use
/// clear_values when rewriting computations invalidates intermediate shapes.
pub fn Model::rewrite(
  self : Model,
  additions : ArrayView[NodeSpec],
  remove~ : ArrayView[Int32] = [],
  rename_inputs~ : Map[String, String] = {},
  rename_outputs~ : Map[String, String] = {},
  attributes~ : Map[Int32, Map[String, AttributeValue]] = {},
  opsets~ : Map[String, Int32] = {},
  clear_values~ : Bool = false,
) -> Model raise @mtc.InputError {
  let deleted = Map([])
  let raw = self.graph.all(1)
  for index in remove {
    guard index >= 0 && index < raw.length() && !deleted.contains(index) else {
      raise @mtc.InvalidInput(
        "invalid or repeated removed node index: \{index}",
      )
    }
    deleted[index] = true
  }
  for index, _ in attributes {
    guard index >= 0 && index < raw.length() && !deleted.contains(index) else {
      raise @mtc.InvalidInput("invalid node for attribute edits: \{index}")
    }
  }
  let symbols = self.names()
  for table in [rename_inputs, rename_outputs] {
    for old, next in table {
      guard symbols.contains(old) && !next.is_blank() else {
        raise @mtc.InvalidInput("invalid tensor rename: \{old} -> \{next}")
      }
    }
  }
  let domains = Map([])
  let imports = self.header.all(8)
  for item in self.info.opsets {
    domains[item.domain] = item.version
  }
  for domain, version in opsets {
    guard version > 0 && domains.get(domain).unwrap_or(version) == version else {
      raise @mtc.InvalidInput("invalid or conflicting opset for '\{domain}'")
    }
    if !domains.contains(domain) {
      let entry : Message = {
        fields: [
          { tag: 1, value: string_value(domain), },
          { tag: 2, value: Number(version.to_uint64()), },
        ],
      }
      imports.push(entry.nested())
      domains[domain] = version
    }
  }
  let result = []
  let names = Map([])
  for i, n in self.info.nodes {
    if deleted.contains(i) {
      continue
    }
    let mut node = raw[i]
    if !n.name.is_empty() {
      names[n.name] = true
    }
    if !rename_inputs.is_empty() &&
      n.attributes.any(a => a.kind is ("graph" | "graphs")) {
      for name in hidden_inputs(node.message(), 0) {
        guard !rename_inputs.contains(name) else {
          raise @mtc.InvalidInput("cannot redirect captured input '\{name}'")
        }
      }
    }
    if n.inputs.any(k => rename_inputs.contains(k)) {
      node = renamed_node(node, 1, rename_inputs)
    }
    if n.outputs.any(k => rename_outputs.contains(k)) {
      node = renamed_node(node, 2, rename_outputs)
    }
    if attributes.get(i) is Some(changes) {
      node = update_attributes(node, changes)
    }
    result.push(node)
  }
  for n in additions {
    guard domains.contains(n.domain) else {
      raise @mtc.InvalidInput("operator domain '\{n.domain}' is not imported")
    }
    guard n.name.is_empty() || !names.contains(n.name) else {
      raise @mtc.InvalidInput("duplicate new node name: \{n.name}")
    }
    guard n.outputs.any(s => !s.is_blank()) else {
      raise @mtc.InvalidInput("a new node must have a named output")
    }
    names[n.name] = true
    result.push(
      make_node(n.op, n.inputs, n.outputs, n.name, n.domain, n.attributes),
    )
  }
  let graph = self.graph.replacing(1, result)
  let updated = assemble(
    self.header.replacing(8, imports),
    if clear_values {
      graph.replacing(13, [])
    } else {
      graph
    },
  )
  let available = updated.names()
  for port in self.info.outputs {
    guard available.contains(port.name) else {
      raise @mtc.InvalidInput("rewrite removed graph output '\{port.name}'")
    }
  }
  updated.toposort()
}

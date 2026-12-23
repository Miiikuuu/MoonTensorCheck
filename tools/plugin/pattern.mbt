// SPDX-License-Identifier: Apache-2.0

///|
#derive(FromJson)
priv struct Rule {
  op : String
  domain : String?
  inputs : Array[String]
  outputs : Array[String]
  attributes : Map[String, Json]?
}

///|
#derive(FromJson)
priv struct Capture {
  node : Int32
  name : String
}

///|
#derive(FromJson)
priv struct Definition {
  name : String
  op : String
  domain : String?
  opset : Int32?
  nodes : Array[Rule]
  inputs : Array[String]
  outputs : Array[String]
  constants : Array[String]?
  attributes : Map[String, Json]?
  copy_attributes : Map[String, Capture]?
}

///|
/// A validated, ordered graph pattern. Every node must contribute to the
/// final node. Earlier outputs may also be exported as plugin outputs.
struct Pattern {
  definition : Definition
}

///|
/// Plugin identifier as declared in the pattern file.
pub fn Pattern::name(self : Pattern) -> String {
  self.definition.name
}

///|
fn keys_only(doc : Json, keys : Array[String]) -> Unit raise @mtc.InputError {
  guard doc is Object(fields) else {
    raise @mtc.InvalidInput("expected a plugin object")
  }
  for key, _ in fields {
    guard keys.contains(key) else {
      raise @mtc.InvalidInput("unknown plugin pattern field: \{key}")
    }
  }
}

///|
/// Parse a declarative pattern without executing Python. Symbols in rule
/// inputs refer to pattern inputs, constants or earlier node outputs.
pub fn pattern(text : String) -> Pattern raise @mtc.InputError {
  let doc = @json.parse(
    text,
    preserve_number_repr=true,
    reject_duplicate_keys=true,
  ) catch {
    e => raise @mtc.InvalidInput("invalid plugin pattern: \{e}")
  }
  keys_only(doc, [
    "name", "op", "domain", "opset", "nodes", "inputs", "outputs", "constants", "attributes",
    "copy_attributes",
  ])
  if doc is Object(fields) && fields.get("nodes") is Some(Array(items)) {
    for item in items {
      keys_only(item, ["op", "domain", "inputs", "outputs", "attributes"])
    }
  }
  let d : Definition = @json.from_json(doc) catch {
    e => raise @mtc.InvalidInput("invalid plugin pattern: \{e}")
  }
  check_plugin(d.name, d.op, d.domain.unwrap_or(""), d.opset.unwrap_or(1))
  check_boundary(d.inputs, d.outputs)
  guard !d.nodes.is_empty() else {
    raise @mtc.InvalidInput("missing plugin pattern nodes")
  }
  let defined = Map([])
  let used = Map([])
  for name in d.inputs {
    defined[name] = true
  }
  if d.constants is Some(names) {
    for name in names {
      guard !name.is_blank() else {
        raise @mtc.InvalidInput("blank constant symbol")
      }
      defined[name] = true
    }
  }
  for i, rule in d.nodes {
    guard !rule.op.is_blank() && rule.outputs.any(s => !s.is_blank()) else {
      raise @mtc.InvalidInput("invalid operator at pattern node \{i}")
    }
    for input in rule.inputs {
      if input.is_empty() {
        continue
      }
      guard defined.contains(input) else {
        raise @mtc.InvalidInput("undefined or forward symbol: \{input}")
      }
      used[input] = true
    }
    for output in rule.outputs {
      if output.is_empty() {
        continue
      }
      guard !output.is_blank() && !defined.contains(output) else {
        raise @mtc.InvalidInput("duplicate or blank pattern symbol: \{output}")
      }
      defined[output] = true
    }
    if rule.attributes is Some(attrs) {
      for _, value in attrs {
        ignore(@onnx.attribute_value(value))
      }
    }
  }
  for name in d.inputs + d.constants.unwrap_or([]) {
    guard used.contains(name) else {
      raise @mtc.InvalidInput("unused boundary symbol: \{name}")
    }
  }
  for name in d.outputs {
    guard d.nodes.any(n => n.outputs.contains(name)) else {
      raise @mtc.InvalidInput("undefined plugin output: \{name}")
    }
  }
  let final_node = d.nodes[d.nodes.length() - 1]
  guard final_node.outputs.any(k => d.outputs.contains(k)) else {
    raise @mtc.InvalidInput("the final node must produce a plugin output")
  }
  let needed = Map([])
  for i = d.nodes.length() - 1; i >= 0; i = i - 1 {
    let rule = d.nodes[i]
    guard i == d.nodes.length() - 1 || rule.outputs.any(k => needed.contains(k)) else {
      raise @mtc.InvalidInput("disconnected node \{i} in plugin pattern")
    }
    for input in rule.inputs {
      if !input.is_empty() {
        needed[input] = true
      }
    }
  }
  if d.attributes is Some(attrs) {
    for name, value in attrs {
      guard !name.is_blank() else {
        raise @mtc.InvalidInput("empty replacement attribute name")
      }
      ignore(@onnx.attribute_value(value))
    }
  }
  if d.copy_attributes is Some(captures) {
    for key, capture in captures {
      guard capture.node >= 0 &&
        capture.node < d.nodes.length() &&
        !capture.name.is_blank() &&
        !key.is_blank() &&
        !d.attributes.unwrap_or({}).contains(key) else {
        raise @mtc.InvalidInput("invalid attribute capture: \{key}")
      }
    }
  }
  { definition: d, }
}

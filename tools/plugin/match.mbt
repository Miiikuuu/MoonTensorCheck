// SPDX-License-Identifier: Apache-2.0

///|
fn bind(
  names : Map[String, String],
  symbols : Array[String],
  actual : ReadOnlyArray[String],
) -> Bool {
  if symbols.length() != actual.length() {
    return false
  }
  for i, key in symbols {
    let value = actual[i]
    if key.is_empty() != value.is_empty() {
      return false
    }
    if key.is_empty() {
      continue
    }
    if names.get(key) is Some(previous) && previous != value {
      return false
    }
    names[key] = value
  }
  true
}

///|
// Attribute predicates use ONNX precision. Comparing integer lexemes
// directly keeps adjacent 64-bit values distinct above 2^53.
fn equal_value(kind : String, actual : Json, expected : Json) -> Bool {
  match (actual, expected) {
    (Number(x, repr=a), Number(y, repr=b)) =>
      if kind is ("int" | "ints") {
        a == b
      } else {
        Float::from_double(x) == Float::from_double(y)
      }
    (Array(x), Array(y)) => {
      if x.length() != y.length() {
        return false
      }
      for i, v in x {
        if !equal_value(kind, v, y[i]) {
          return false
        }
      }
      true
    }
    _ => actual == expected
  }
}

///|
fn Rule::matches(self : Rule, node : @onnx.Node) -> Bool {
  if node.op != self.op || node.domain != self.domain.unwrap_or("") {
    return false
  }
  if self.attributes is Some(attrs) {
    for name, expected in attrs {
      guard node.attributes.any(a => {
        a.name == name && equal_value(a.kind, a.value, expected)
      }) else {
        return false
      }
    }
  }
  true
}

///|
fn capture_value(a : @onnx.Attribute) -> Json raise @mtc.InputError {
  match a.kind {
    "int" | "ints" | "string" | "strings" => a.value
    "float" | "floats" => serial_value(a.value)
    _ =>
      raise @mtc.InvalidInput(
        "unsupported captured attribute '\{a.name}' of kind \{a.kind}",
      )
  }
}

///|
fn Index::at_node(
  self : Index,
  d : Definition,
  anchor : @onnx.Node,
) -> Instance? raise @mtc.InputError {
  let names = Map([])
  let region = Map([])
  let matched = Map([])
  // Follow only bound edges from the final node. Reused symbols must
  // resolve to the same tensor even when a pattern has several branches.
  for i = d.nodes.length() - 1; i >= 0; i = i - 1 {
    let rule = d.nodes[i]
    let node = if i == d.nodes.length() - 1 {
      anchor
    } else {
      let mut candidate = None
      for symbol in rule.outputs {
        if names.get(symbol) is Some(actual) {
          candidate = self.writers.get(actual)
          break
        }
      }
      guard candidate is Some(node) else { return None }
      node
    }
    guard !region.contains(node.index) &&
      !self.captures.contains(node.index) &&
      rule.matches(node) &&
      bind(names, rule.inputs, node.inputs) &&
      bind(names, rule.outputs, node.outputs) else {
      return None
    }
    matched[i] = node
    region[node.index] = true
  }
  if d.constants is Some(keys) &&
    !keys.all(k => self.constants.contains(names[k])) {
    return None
  }
  let inputs = d.inputs.map(k => names[k])
  let outputs = d.outputs.map(k => names[k])
  for name in inputs {
    if self.writers.get(name) is Some(node) && region.contains(node.index) {
      return None
    }
  }
  guard self.closed(region, outputs) else { return None }
  let attrs = d.attributes.unwrap_or({}).copy()
  if d.copy_attributes is Some(captures) {
    for key, capture in captures {
      let node = matched[capture.node]
      guard node.attributes.iter().filter(a => a.name == capture.name).next()
        is Some(value) else {
        return None
      }
      attrs[key] = capture_value(value)
    }
  }
  Some({ inputs, outputs, attributes: attrs, })
}

///|
/// Match all patterns in declaration order. Each pattern reports all
/// closed occurrences in model order, including alternatives that overlap.
pub fn find(
  source : @onnx.Model,
  patterns : ArrayView[Pattern],
) -> Array[Replacement] raise @mtc.InputError {
  let idx = index_model(source)
  let by_op = Map([])
  for node in idx.graph.nodes {
    if !by_op.contains(node.op) {
      by_op[node.op] = []
    }
    by_op[node.op].push(node)
  }
  let result = []
  let names = Map([])
  for pattern in patterns {
    let d = pattern.definition
    guard !names.contains(d.name) else {
      raise @mtc.InvalidInput("duplicate plugin pattern: \{d.name}")
    }
    names[d.name] = true
    let instances = []
    let last = d.nodes[d.nodes.length() - 1]
    for node in by_op.get(last.op).unwrap_or([]) {
      if idx.at_node(d, node) is Some(item) {
        instances.push(item)
      }
    }
    result.push(Replacement::{
      name: d.name,
      op: d.op,
      domain: d.domain.unwrap_or(""),
      opset: d.opset.unwrap_or(1),
      instances,
    })
  }
  result
}

// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from the report layout in Polygraphy tools/check/subtool/lint.py.
// The static checker below works directly on the ONNX graph in MoonBit.

///|
/// A diagnostic for a graph or a set of nodes.
#derive(ToJson)
pub struct LintEntry {
  level : String
  source : String
  message : String
  nodes : ReadOnlyArray[String]
}

///|
/// Names of checked nodes in the order they appear in the graph.
#derive(ToJson)
pub struct LintSummary {
  passing : ReadOnlyArray[String]
  failing : ReadOnlyArray[String]
  skipped : ReadOnlyArray[String]
}

///|
/// Static graph diagnostics and any runtime error. Warnings alone pass.
#derive(ToJson)
pub struct LintReport {
  passed : Bool
  summary : LintSummary
  lint_entries : ReadOnlyArray[LintEntry]
}

///|
/// Report an invalid model when a graph could not be decoded.
pub fn load_failure(message : String) -> LintReport {
  {
    passed: false,
    summary: { passing: [], failing: [], skipped: [], },
    lint_entries: [
      { level: "exception", source: "onnx_loader", message, nodes: [], },
    ],
  }
}

///|
/// Associate a runtime failure with the named node when available. A whole
/// session error does not imply successful runtime checks of earlier nodes.
pub fn LintReport::runtime_failure(
  self : LintReport,
  message : String,
) -> LintReport {
  let nodes = []
  for name in self.summary.passing {
    if message.contains("Node (\{name})") ||
      message.contains("Name:'\{name}'") ||
      message.contains("node name: \{name} ") {
      nodes.push(name)
    }
  }
  let failing = self.summary.failing[:].to_owned()
  let skipped = self.summary.skipped[:].to_owned()
  for name in self.summary.passing {
    if !nodes.contains(name) {
      skipped.push(name)
    }
  }
  failing.append(nodes)
  let entries = self.lint_entries[:].to_owned()
  entries.push({
    level: "exception",
    source: "onnxruntime",
    message,
    nodes: ReadOnlyArray::from_array(nodes),
  })
  {
    passed: false,
    summary: {
      passing: [],
      failing: ReadOnlyArray::from_array(failing),
      skipped: ReadOnlyArray::from_array(skipped),
    },
    lint_entries: ReadOnlyArray::from_array(entries),
  }
}

///|
priv struct Diagnostics {
  entries : Array[LintEntry]
  failed : Map[String, Bool]
  mut passed : Bool
}

///|
fn Diagnostics::add(
  self : Diagnostics,
  message : String,
  node? : String,
  warning~ : Bool = false,
) -> Unit {
  if !warning {
    self.passed = false
    if node is Some(name) {
      self.failed[name] = true
    }
  }
  let nodes : ReadOnlyArray[String] = if node is Some(name) {
    [name]
  } else {
    []
  }
  self.entries.push({
    source: "moon_tensor_check",
    level: if warning {
      "warning"
    } else {
      "exception"
    },
    nodes,
    message,
  })
}

///|
/// Use a position-based label for unnamed nodes.
pub fn Node::label(self : Node) -> String {
  if self.name.is_empty() {
    "\{self.op}#\{self.index}"
  } else {
    self.name
  }
}

///|
fn check_port(d : Diagnostics, port : TensorInfo, kind : String) -> Unit {
  if port.name.is_empty() {
    d.add("unnamed graph \{kind}")
  }
  if port.dtype is ("undefined" | "unknown") {
    d.add("\{kind} \{port.name} has no element type")
  } else if port.shape is None && @mtc.DataType::parse(port.dtype) is Some(_) {
    d.add("\{kind} \{port.name} has no shape")
  }
}

///|
fn check_initializer(
  weight : Message,
  info : Weight,
) -> Unit raise @mtc.InputError {
  if weight.reference() is Some(_) {
    return
  }
  if @mtc.DataType::parse(info.dtype) is Some(dtype) {
    if weight.one(9) is Some(Blob(data)) {
      let mut count = if info.shape.contains(0) { 0 } else { 1 }
      for dim in info.shape {
        guard dim == 0 || count <= @int.MAX_VALUE / dim else {
          raise @mtc.InvalidInput(
            "\{info.name}: initializer exceeds element limit",
          )
        }
        count *= dim
      }
      guard data.length() % dtype.itemsize() == 0 &&
        data.length() / dtype.itemsize() == count &&
        weight.number(14) == 0L &&
        !weight.fields.any(f => f.tag is (4 | 5 | 6 | 7 | 10 | 11)) else {
        raise @mtc.InvalidInput("\{info.name}: invalid raw initializer payload")
      }
    } else {
      ignore(weight.tensor_data(info))
    }
  } else if storage_bits(info.dtype) is Some(_) {
    ignore(weight.packed_payload(info))
  } else if info.dtype == "undefined" {
    raise @mtc.InvalidInput("\{info.name}: missing initializer data type")
  }
}

///|
/// Check imported domains, required graph metadata, definition order, unique
/// producers and initializer payloads. Operator-specific checks belong to
/// the optional runtime stage of the CLI.
pub fn Model::lint(self : Model) -> LintReport raise @mtc.InputError {
  let g = self.info
  let d : Diagnostics = { entries: [], failed: Map([]), passed: true, }
  if g.ir_version == 0 {
    d.add("missing ir_version")
  }
  if g.name.is_empty() {
    d.add("missing graph name")
  }
  let domains = Map([])
  for set in g.opsets {
    if set.version == 0 {
      d.add("invalid opset for domain '\{set.domain}'")
    } else if domains.get(set.domain) is Some(previous) {
      // skl2onnx can repeat an identical import for several pipeline steps.
      if previous == set.version {
        d.add(
          "duplicate opset \{set.version} for domain '\{set.domain}'",
          warning=true,
        )
      } else {
        d.add(
          "conflicting opsets \{previous} and \{set.version} for domain '\{set.domain}'",
        )
      }
    }
    domains[set.domain] = set.version
  }
  if g.ir_version >= 3 && domains.is_empty() {
    d.add("missing opset import")
  }
  let known = Map([])
  for input in g.inputs {
    check_port(d, input, "input")
    if known.contains(input.name) {
      d.add("duplicate graph input '\{input.name}'")
    }
    known[input.name] = true
  }
  let init = Map([])
  let weights = self.graph.all(5)
  for i, item in g.initializers {
    if item.name.is_empty() || init.contains(item.name) {
      d.add("blank or duplicate initializer '\{item.name}'")
    }
    if g.ir_version < 4 && !known.contains(item.name) {
      d.add("initializer '\{item.name}' must be an input for IR < 4")
    }
    check_initializer(weights[i].message(), item) catch {
      @mtc.InvalidInput(msg) => d.add(msg)
    }
    known[item.name] = true
    init[item.name] = true
  }
  for sparse in self.graph.messages(15) {
    guard sparse.sub(1) is Some(t) else {
      d.add("missing sparse initializer values")
      continue
    }
    let name = t.text(8)
    if name.is_empty() || init.contains(name) {
      d.add("blank or duplicate sparse initializer '\{name}'")
    }
    known[name] = true
    init[name] = true
  }
  let names = Map([])
  let referenced = Map([])
  let skipped_nodes = Map([])
  let blocked = Map([])
  let wires = self.graph.all(1)
  for n in g.nodes {
    let node = n.label()
    if !n.name.is_empty() && names.contains(n.name) {
      d.add("duplicate node name '\{n.name}'", node~, warning=true)
    }
    names[n.name] = true
    if n.op.is_empty() {
      d.add("missing operator type", node~)
    }
    if g.ir_version >= 3 && !domains.contains(n.domain) {
      d.add("missing opset import for domain '\{n.domain}'", node~)
    }
    let attr_names = Map([])
    for attr in n.attributes {
      if attr.name.is_empty() || attr_names.contains(attr.name) {
        d.add("blank or duplicate attribute '\{attr.name}'", node~)
      }
      attr_names[attr.name] = true
    }
    let reads = n.inputs[:].to_owned()
    if n.attributes.any(a => a.kind is ("graph" | "graphs")) {
      reads.append(hidden_inputs(wires[n.index].message(), 0))
    }
    for name in reads {
      if name.is_empty() {
        continue
      }
      if !known.contains(name) {
        d.add("input '\{name}' is missing or used before its producer", node~)
      }
      if blocked.contains(name) {
        skipped_nodes[n.index] = true
      }
      referenced[name] = true
    }
    if n.inputs.is_empty() && n.outputs.is_empty() {
      d.add("node has neither inputs nor outputs", node~)
    }
    for name in n.outputs {
      if name.is_empty() {
        continue
      }
      if known.contains(name) {
        d.add("multiple producers for '\{name}'", node~)
      }
      known[name] = true
    }
    if d.failed.contains(node) || skipped_nodes.contains(n.index) {
      for name in n.outputs {
        blocked[name] = true
      }
    }
  }
  let outputs = Map([])
  for out in g.outputs {
    check_port(d, out, "output")
    if !known.contains(out.name) {
      d.add("graph output '\{out.name}' has no producer")
    }
    if outputs.contains(out.name) {
      d.add("duplicate graph output '\{out.name}'")
    }
    outputs[out.name] = true
    referenced[out.name] = true
  }
  for name, _ in init {
    if !referenced.contains(name) {
      d.add("unused initializer '\{name}'", warning=true)
    }
  }
  let passing = []
  let failing = []
  let skipped = []
  for n in g.nodes {
    let label = n.label()
    if d.failed.contains(label) {
      failing.push(label)
    } else if skipped_nodes.contains(n.index) {
      skipped.push(label)
    } else {
      passing.push(label)
    }
  }
  {
    passed: d.passed,
    summary: {
      passing: ReadOnlyArray::from_array(passing),
      failing: ReadOnlyArray::from_array(failing),
      skipped: ReadOnlyArray::from_array(skipped),
    },
    lint_entries: ReadOnlyArray::from_array(d.entries),
  }
}

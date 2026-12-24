// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's ExtractSubgraph. Walk backwards from the
// selected outputs and stop at each new input boundary.

///|
fn fresh_name(names : Map[String, Bool], base : String) -> String {
  let mut name = base
  let mut index = 0
  while names.contains(name) {
    index += 1
    name = "\{base}_\{index}"
  }
  names[name] = true
  name
}

///|
fn renamed_node(
  data : Value,
  tag : Int32,
  replacements : Map[String, String],
) -> Value raise @mtc.InputError {
  if replacements.is_empty() {
    return data
  }
  let node = data.message()
  let ports = node.all(tag)
  let mut changed = false
  for i, port in ports {
    if replacements.get(port.text()) is Some(new_name) {
      ports[i] = string_value(new_name)
      changed = true
    }
  }
  if changed {
    node.replacing(tag, ports).nested()
  } else {
    data
  }
}

///|
/// Extract a subgraph between existing tensors, in the supplied port order.
/// Missing input dependencies are errors. Keep unused explicit inputs unless
/// trim_inputs is requested. The source model remains unchanged.
pub fn Model::extract(
  self : Model,
  inputs? : Array[String],
  outputs? : Array[String],
  trim_inputs~ : Bool = false,
) -> Model raise @mtc.InputError {
  self.extract_impl(inputs?, outputs?, trim_inputs~)
}

///|
fn Model::extract_impl(
  self : Model,
  inputs? : Array[String],
  outputs? : Array[String],
  trim_inputs~ : Bool = false,
  probe~ : Bool = false,
) -> Model raise @mtc.InputError {
  let ins = inputs.unwrap_or_else(() => {
    self.info.inputs.iter().map(t => t.name).collect()
  })
  let outs = outputs.unwrap_or_else(() => {
    self.info.outputs.iter().map(t => t.name).collect()
  })
  let nested = Map([])
  let deps = self.dependencies(reserved=nested)
  let symbols = self.names()
  for name, _ in deps.constants {
    symbols[name] = true
  }
  let cuts = Map([])
  ensure_known(ins, symbols)
  ensure_known(outs, symbols)
  for name in nested.keys() {
    symbols[name] = true
  }
  guard !outs.is_empty() else {
    raise @mtc.InvalidInput("no subgraph outputs selected")
  }
  for name in ins {
    cuts[name] = true
  }
  let used = Map([])
  let keep = FixedArray::make(self.info.nodes.length(), false)
  let todo = outs[:].to_owned()
  while todo.pop() is Some(name) {
    if used.contains(name) {
      continue
    }
    used[name] = true
    if cuts.contains(name) || deps.constants.contains(name) {
      continue
    }
    guard deps.producer.get(name) is Some(index) else {
      raise @mtc.InvalidInput(
        "input '\{name}' is required by the selected outputs",
      )
    }
    if !keep[index] {
      keep[index] = true
      todo.append(deps.reads[index])
    }
  }
  let types = self.types()
  let inputs = if trim_inputs { ins.filter(n => used.contains(n)) } else { ins }
  for name in inputs {
    used[name] = true
  }
  let input_ports = select_ports(inputs, types)
  let output_ports = select_ports(outs, types, allow_untyped=probe)
  let original = self.graph.all(1)
  let nodes = []
  for n in self.info.nodes {
    if !keep[n.index] {
      continue
    }
    let rename = Map([])
    // A retained multi-output producer may also write a new graph input.
    // Disconnect only that output and preserve all of its siblings.
    for output in n.outputs {
      if cuts.contains(output) {
        rename[output] = fresh_name(symbols, output + "__unused")
      } else if !output.is_empty() {
        used[output] = true
      }
    }
    nodes.push(renamed_node(original[n.index], 2, rename))
  }
  let annotations = []
  for raw in self.graph.all(14) {
    let annotation = raw.message()
    if used.contains(annotation.text(1)) {
      annotations.push(raw)
      for entry in annotation.messages(2) {
        used[entry.text(2)] = true
      }
    }
  }
  let weights = []
  let all_weights = self.graph.all(5)
  for i, w in self.info.initializers {
    if used.contains(w.name) {
      weights.push(all_weights[i])
    }
  }
  let sparse = []
  for raw in self.graph.all(15) {
    guard raw.message().sub(1) is Some(tensor) else {
      raise @mtc.InvalidInput("missing sparse initializer values")
    }
    if used.contains(tensor.text(8)) {
      sparse.push(raw)
    }
  }
  let declared = Map([])
  for name in outs {
    declared[name] = true
  }
  for name in inputs {
    declared[name] = true
  }
  let values = []
  for tag in [13, 12] {
    for value in self.graph.all(tag) {
      let name = value.message().text(1)
      if used.contains(name) && !declared.contains(name) {
        values.push(value)
        declared[name] = true
      }
    }
  }
  let graph = self.graph
    .replacing(1, nodes)
    .replacing(5, weights)
    .replacing(11, input_ports)
    .replacing(12, output_ports)
    .replacing(13, values)
    .replacing(14, annotations)
    .replacing(15, sparse)
  self.edit_graph(graph)
}

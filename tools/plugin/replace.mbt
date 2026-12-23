// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/plugin/subtool/replace.py. Resolve the
// complete replacement region before changing any producer or consumer.

///|
priv struct Index {
  graph : @onnx.GraphInfo
  writers : Map[String, @onnx.Node]
  readers : Map[String, Array[Int32]]
  captures : Map[Int32, Array[String]]
  constants : Map[String, Bool]
  outputs : Map[String, Bool]
  names : Map[String, Bool]
}

///|
fn index_model(source : @onnx.Model) -> Index raise @mtc.InputError {
  let graph = source.info()
  let writers = Map([])
  let readers = Map([])
  let constants = Map([])
  let outputs = Map([])
  let names = Map([])
  let captures = source.captures()
  for port in graph.outputs {
    outputs[port.name] = true
  }
  for value in graph.initializers {
    constants[value.name] = true
  }
  for node in graph.nodes {
    if !node.name.is_empty() {
      names[node.name] = true
    }
    for name in node.outputs {
      if name.is_empty() {
        continue
      }
      guard !writers.contains(name) && !constants.contains(name) else {
        raise @mtc.InvalidInput("multiple producers for \{name}")
      }
      writers[name] = node
    }
    for name in node.inputs {
      if name.is_empty() {
        continue
      }
      if !readers.contains(name) {
        readers[name] = []
      }
      readers[name].push(node.index)
    }
    if captures.get(node.index) is Some(hidden) {
      for name in hidden {
        if !readers.contains(name) {
          readers[name] = []
        }
        readers[name].push(node.index)
      }
    }
  }
  { graph, writers, readers, constants, outputs, names, captures, }
}

///|
// Every hidden output must be internal to the replacement. A graph output
// is a reader even when no downstream node consumes the value.
fn Index::closed(
  self : Index,
  region : Map[Int32, Bool],
  outputs : Array[String],
) -> Bool {
  for idx, _ in region {
    for name in self.graph.nodes[idx].outputs {
      if name.is_empty() || outputs.contains(name) {
        continue
      }
      if self.outputs.contains(name) {
        return false
      }
      if self.readers.get(name) is Some(users) &&
        users.any(i => !region.contains(i)) {
        return false
      }
    }
  }
  true
}

///|
fn Index::region(
  self : Index,
  item : Instance,
) -> Map[Int32, Bool] raise @mtc.InputError {
  let region = Map([])
  let inputs = Map([])
  for name in item.inputs {
    inputs[name] = false
  }
  for name in item.outputs {
    guard self.writers.contains(name) else {
      raise @mtc.InvalidInput("no producer for plugin output '\{name}'")
    }
  }
  let pending = item.outputs.copy()
  while pending.pop() is Some(name) {
    if name.is_empty() {
      continue
    }
    if inputs.contains(name) {
      inputs[name] = true
      continue
    }
    if self.constants.contains(name) {
      continue
    }
    guard self.writers.get(name) is Some(producer) else {
      raise @mtc.InvalidInput("unlisted input '\{name}' in replacement")
    }
    if region.contains(producer.index) {
      continue
    }
    region[producer.index] = true
    guard !self.captures.contains(producer.index) else {
      raise @mtc.InvalidInput(
        "cannot replace a node with captured inputs: \{producer.index}",
      )
    }
    for input in producer.inputs {
      pending.push(input)
    }
  }
  for name, used in inputs {
    guard used else {
      raise @mtc.InvalidInput(
        "plugin input '\{name}' is outside the selected region",
      )
    }
    guard !self.writers.contains(name) ||
      !region.contains(self.writers[name].index) else {
      raise @mtc.InvalidInput(
        "plugin input '\{name}' is defined inside the replaced region",
      )
    }
  }
  guard self.closed(region, item.outputs) else {
    raise @mtc.InvalidInput(
      "replacement would remove a shared intermediate or graph output",
    )
  }
  region
}

///|
/// Replace non-overlapping subgraphs with plugin nodes and discard unused
/// initializers. All replacement boundaries refer to the original graph.
pub fn replace(
  source : @onnx.Model,
  config : ArrayView[Replacement],
) -> @onnx.Model raise @mtc.InputError {
  let idx = index_model(source)
  let removed = Map([])
  let additions = []
  let opsets = Map([])
  let mut serial = 0
  for spec in config {
    spec.validate()
    if spec.instances.is_empty() {
      continue
    }
    if !spec.domain.is_empty() {
      guard opsets.get(spec.domain).unwrap_or(spec.opset) == spec.opset else {
        raise @mtc.InvalidInput("conflicting versions for \{spec.domain}")
      }
      opsets[spec.domain] = spec.opset
    }
    for item in spec.instances {
      let region = idx.region(item)
      for i, _ in region {
        guard !removed.contains(i) else {
          raise @mtc.InvalidInput("overlapping plugin instances at node \{i}")
        }
        removed[i] = true
      }
      let attrs = Map([])
      for key, value in item.attributes {
        attrs[key] = @onnx.attribute_value(value)
      }
      let mut name = "\{spec.name}_\{serial}"
      while idx.names.contains(name) {
        serial += 1
        name = "\{spec.name}_\{serial}"
      }
      idx.names[name] = true
      serial += 1
      additions.push(@onnx.NodeSpec::{
        name,
        op: spec.op,
        domain: spec.domain,
        inputs: item.inputs,
        outputs: item.outputs,
        attributes: attrs,
      })
    }
  }
  if additions.is_empty() {
    return source
  }
  source.rewrite(additions, remove=removed.keys().collect(), opsets~).extract()
}

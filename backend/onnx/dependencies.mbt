// SPDX-License-Identifier: Apache-2.0

///|
// A node in a control-flow graph can read values from the enclosing graph
// without listing them as inputs to If, Loop or Scan. Preserve these edges
// during cleanup, extraction and topological ordering.
fn captured_names(
  graph : Message,
  depth : Int32,
  reserved : Map[String, Bool]?,
) -> Array[String] raise @mtc.InputError {
  guard depth <= 64 else {
    raise @mtc.InvalidInput("ONNX: nested graph depth exceeds 64")
  }
  let defined = Map([])
  for v in graph.messages(11) {
    defined[v.text(1)] = true
  }
  for t in graph.messages(5) {
    defined[t.text(8)] = true
  }
  for s in graph.messages(15) {
    if s.sub(1) is Some(t) {
      defined[t.text(8)] = true
    }
  }
  let nodes = graph.messages(1)
  for n in nodes {
    for out in n.all(2) {
      defined[out.text()] = true
    }
  }
  // An inserted outer definition must not shadow a local definition in
  // a nested graph. Record names during the existing capture traversal.
  if reserved is Some(names) {
    for name in defined.keys() {
      names[name] = true
    }
  }
  let references = Map([])
  for n in nodes {
    for input in n.all(1) {
      let name = input.text()
      if !name.is_empty() && !defined.contains(name) {
        references[name] = true
      }
    }
    for name in hidden_inputs(n, depth, reserved?) {
      if !defined.contains(name) {
        references[name] = true
      }
    }
  }
  for out in graph.messages(12) {
    let name = out.text(1)
    if !defined.contains(name) {
      references[name] = true
    }
  }
  references.keys().collect()
}

///|
fn hidden_inputs(
  node : Message,
  depth : Int32,
  reserved? : Map[String, Bool],
) -> Array[String] raise @mtc.InputError {
  let captures = []
  for attr in node.messages(5) {
    for tag in [6, 11] {
      for graph in attr.messages(tag) {
        captures.append(captured_names(graph, depth + 1, reserved))
      }
    }
  }
  captures
}

///|
/// Outer values read implicitly by control-flow subgraphs, keyed by the
/// enclosing node's index. A value may be read by more than one branch.
pub fn Model::captures(
  self : Model,
) -> Map[Int32, Array[String]] raise @mtc.InputError {
  self.collect_captures(None)
}

///|
fn Model::collect_captures(
  self : Model,
  reserved : Map[String, Bool]?,
) -> Map[Int32, Array[String]] raise @mtc.InputError {
  let result = Map([])
  let mut wires = []
  for node in self.info.nodes {
    if node.attributes.any(a => a.kind is ("graph" | "graphs")) {
      if wires.is_empty() {
        wires = self.graph.all(1)
      }
      let reads = hidden_inputs(wires[node.index].message(), 0, reserved?)
      if !reads.is_empty() {
        result[node.index] = reads
      }
    }
  }
  result
}

///|
priv struct Dependencies {
  // Map value → defining node. Inputs and constant initializers have no
  // defining node. Reads contain both explicit and implicit references.
  producer : Map[String, Int32]
  reads : Array[Array[String]]
  constants : Map[String, Bool]
}

///|
fn Model::constant_names(
  self : Model,
) -> Map[String, Bool] raise @mtc.InputError {
  let constants = Map([])
  for item in self.info.initializers {
    constants[item.name] = true
  }
  for sparse in self.graph.messages(15) {
    if sparse.sub(1) is Some(tensor) {
      constants[tensor.text(8)] = true
    }
  }
  constants
}

///|
fn Model::dependencies(
  self : Model,
  reserved? : Map[String, Bool],
) -> Dependencies raise @mtc.InputError {
  let constants = self.constant_names()
  let producer = Map([])
  let reads = []
  let captures = self.collect_captures(reserved)
  for n in self.info.nodes {
    let deps = []
    for name in n.inputs {
      if !name.is_empty() {
        deps.push(name)
      }
    }
    if captures.get(n.index) is Some(implicit) {
      deps.append(implicit)
    }
    reads.push(deps)
    for name in n.outputs {
      if name.is_empty() {
        continue
      }
      guard !producer.contains(name) && !constants.contains(name) else {
        raise @mtc.InvalidInput("multiple producers for '\{name}'")
      }
      producer[name] = n.index
    }
  }
  { producer, reads, constants, }
}

///|
/// Return an equivalent graph in dependency order using a linear-time
/// queue. A missing producer or cycle is an error, including captured uses.
pub fn Model::toposort(self : Model) -> Model raise @mtc.InputError {
  let order = self.topological_order(self.dependencies())
  for i, index in order {
    if index != i {
      let original = self.graph.all(1)
      return self.edit_graph(
        self.graph.replacing(1, order.map(j => original[j])),
      )
    }
  }
  self
}

///|
// Pure inspection and transformations that emit new nodes can reuse this
// index order without assembling an intermediate copy of the model.
fn Model::topological_order(
  self : Model,
  deps : Dependencies,
) -> Array[Int32] raise @mtc.InputError {
  let count = self.info.nodes.length()
  let indegree = FixedArray::make(count, 0)
  let users : FixedArray[Array[Int32]] = FixedArray::makei(count, _ => [])
  let queue = []
  let inputs = Map([])
  for port in self.info.inputs {
    guard !deps.producer.contains(port.name) else {
      raise @mtc.InvalidInput("graph input '\{port.name}' also has a producer")
    }
    inputs[port.name] = true
  }
  for i, names in deps.reads {
    for name in names {
      if deps.producer.get(name) is Some(index) {
        indegree[i] += 1
        users[index].push(i)
      } else if !inputs.contains(name) && !deps.constants.contains(name) {
        raise @mtc.InvalidInput("undefined input '\{name}' at node \{i}")
      }
    }
    if indegree[i] == 0 {
      queue.push(i)
    }
  }
  let mut cursor = 0
  while cursor < queue.length() {
    let index = queue[cursor]
    for user in users[index] {
      indegree[user] -= 1
      if indegree[user] == 0 {
        queue.push(user)
      }
    }
    cursor += 1
  }
  guard cursor == count else {
    raise @mtc.InvalidInput("graph contains a dependency cycle")
  }
  queue
}

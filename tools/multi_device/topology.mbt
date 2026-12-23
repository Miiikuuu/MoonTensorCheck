// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's GraphTraverser and attention patterns. Node
// indices remain unambiguous when the input graph omits operation names.

///|
priv struct Topology {
  graph : @onnx.GraphInfo
  writers : Map[String, @onnx.Node]
  readers : Map[String, Array[@onnx.Node]]
  weights : Map[String, @onnx.Weight]
  ports : Map[String, @onnx.TensorInfo]
  names : Map[String, Bool]
}

///|
fn topology(model : @onnx.Model) -> Topology raise @mtc.InputError {
  let graph = model.info()
  let writers = Map([])
  let readers = Map([])
  let weights = Map([])
  let ports = Map([])
  let names = Map([])
  for list in [graph.values, graph.inputs, graph.outputs] {
    for port in list {
      ports[port.name] = port
      names[port.name] = true
    }
  }
  for tensor in graph.initializers {
    guard !weights.contains(tensor.name) else {
      raise @mtc.InvalidInput("duplicate weight \{tensor.name}")
    }
    weights[tensor.name] = tensor
    names[tensor.name] = true
  }
  for node in graph.nodes {
    names[node.name] = true
    for name in node.outputs {
      if name.is_empty() {
        continue
      }
      guard !writers.contains(name) && !weights.contains(name) else {
        raise @mtc.InvalidInput("multiple producers for \{name}")
      }
      writers[name] = node
      names[name] = true
    }
    for name in node.inputs {
      if name.is_empty() {
        continue
      }
      if !readers.contains(name) {
        readers[name] = []
      }
      readers[name].push(node)
    }
  }
  { graph, writers, readers, weights, ports, names, }
}

///|
fn Topology::rank(self : Topology, name : String) -> Int32? {
  if self.ports.get(name) is Some(port) && port.shape is Some(shape) {
    Some(shape.length())
  } else if self.weights.get(name) is Some(t) {
    Some(t.shape.length())
  } else {
    None
  }
}

///|
fn Topology::op(
  self : Topology,
  name : String,
  op : String,
  arity : Int32,
) -> @onnx.Node? {
  if self.writers.get(name) is Some(node) &&
    node.op == op &&
    node.inputs.length() == arity &&
    node.outputs.length() == 1 {
    Some(node)
  } else {
    None
  }
}

///|
priv struct Attention {
  q : String
  k : String
  v : String
  score : @onnx.Node
  softmax : @onnx.Node
  product : @onnx.Node
}

///|
fn Topology::scaled_query(
  self : Topology,
  score : @onnx.Node,
) -> (String, String)? {
  guard self.op(score.inputs[0], "Mul", 2) is Some(query) &&
    self.op(score.inputs[1], "Mul", 2) is Some(key) &&
    self.op(query.inputs[1], "Sqrt", 1) is Some(qscale) &&
    self.op(key.inputs[1], "Sqrt", 1) is Some(kscale) &&
    qscale.inputs[0] == kscale.inputs[0] &&
    self.op(qscale.inputs[0], "Cast", 1) is Some(c) &&
    self.op(c.inputs[0], "Div", 2) is Some(div) &&
    self.op(div.inputs[1], "Cast", 1) is Some(b) &&
    self.op(b.inputs[0], "Sqrt", 1) is Some(sqrt) &&
    self.op(sqrt.inputs[0], "Cast", 1) is Some(a) &&
    self.op(a.inputs[0], "Slice", 3) is Some(slice) &&
    self.op(slice.inputs[0], "Shape", 1) is Some(shape) &&
    shape.inputs[0] == query.inputs[0] else {
    return None
  }
  Some((query.inputs[0], key.inputs[0]))
}

///|
fn Topology::attention(
  self : Topology,
  pattern : Int32,
) -> Array[Attention] raise @mtc.InputError {
  guard pattern is (0 | 1) else {
    raise @mtc.InvalidInput("attention pattern must be 0 or 1")
  }
  let matches = []
  for product in self.graph.nodes {
    guard product.op == "MatMul" &&
      product.inputs.length() == 2 &&
      product.outputs.length() == 1 &&
      self.op(product.inputs[0], "Softmax", 1) is Some(softmax) &&
      self.op(softmax.inputs[0], "MatMul", 2) is Some(score) else {
      continue
    }
    let (q, k) = if pattern == 1 {
      guard self.scaled_query(score) is Some(inputs) else { continue }
      inputs
    } else {
      (score.inputs[0], score.inputs[1])
    }
    let v = product.inputs[1]
    matches.push({ q, k, v, score, softmax, product, })
  }
  matches
}

///|
// Visit each node at most once per direction, regardless of the number
// of attention blocks. Emit boundaries in declaration order.
fn Topology::boundaries(
  self : Topology,
  matches : Array[Attention],
  inputs~ : Bool,
  axis~ : Int32,
  rank : Int32?,
) -> Array[ShardTensor] {
  let pending = matches.map(a => a.product)
  let visited = Map([])
  let reached = Map([])
  while pending.pop() is Some(node) {
    if visited.contains(node.index) {
      continue
    }
    visited[node.index] = true
    let edges = if inputs { node.inputs } else { node.outputs }
    for name in edges {
      if name.is_empty() || reached.contains(name) {
        continue
      }
      reached[name] = true
      if inputs {
        if self.writers.get(name) is Some(prev) {
          pending.push(prev)
        }
      } else if self.readers.get(name) is Some(next) {
        pending.append(next)
      }
    }
  }
  let items = []
  let list = if inputs { self.graph.inputs } else { self.graph.outputs }
  for port in list {
    if !reached.contains(port.name) || self.weights.contains(port.name) {
      continue
    }
    let mut index = axis
    let mut dims = rank
    if port.shape is Some(shape) && !shape.is_empty() {
      dims = Some(shape.length())
      for i, d in shape {
        if d is Symbol("sequence_length" | "seq_len") {
          index = i
          break
        }
      }
    }
    items.push(ShardTensor::{
      name: port.name,
      seq_len_idx: index,
      rank: dims,
      polygraphy_class: "ShardTensor",
    })
  }
  items
}

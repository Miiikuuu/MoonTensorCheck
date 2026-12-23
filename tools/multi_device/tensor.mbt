// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's TPManager. Build the common graph once and
// materialize just one rank at a time. Reject ambiguous projections.

///|
/// Reusable plan for a tensor-parallel model. The input model stays intact.
pub struct TensorPlan {
  ranks : Int32
  priv model : @onnx.Model
  priv axes : Map[String, Int32]
}

///|
/// Materialize a zero-based rank, sharing the unmodified parts of the model.
pub fn TensorPlan::rank(
  self : TensorPlan,
  index : Int32,
) -> @onnx.Model raise @mtc.InputError {
  self.model.partition_weights(self.axes, ranks=self.ranks, rank=index)
}

///|
priv struct Partition {
  plan : Plan
  axes : Map[String, Int32]
  consumers : Map[String, Map[Int32, Bool]]
  specs : Map[String, @mtc.TensorSpec]
  attributes : Map[Int32, Map[String, @onnx.AttributeValue]]
}

///|
// Search by distance, favoring a projection in the current block. Never
// traverse into an adjacent attention block via the residual connections.
fn Topology::nearby(
  self : Topology,
  start : String,
  op : String,
  upstream~ : Bool,
  depth~ : Int32 = 20,
) -> @onnx.Node? raise @mtc.InputError {
  let mut frontier = [start]
  let seen = Map([])
  for _ in 0..<depth {
    let next = []
    let mut found = None
    for name in frontier {
      if name.is_empty() {
        continue
      }
      let nodes = if upstream {
        if self.writers.get(name) is Some(n) {
          [n]
        } else {
          continue
        }
      } else {
        self.readers.get(name).unwrap_or([])
      }
      for n in nodes {
        if seen.contains(n.index) {
          continue
        }
        seen[n.index] = true
        if n.op == op {
          guard found is None else {
            raise @mtc.InvalidInput("ambiguous \{op} near \{start}")
          }
          found = Some(n)
        } else if !(n.op is ("MatMul" | "AttentionPlugin" | "Gemm")) {
          if upstream {
            if !n.inputs.is_empty() {
              next.push(n.inputs[0])
            }
          } else {
            for out in n.outputs {
              next.push(out)
            }
          }
        }
      }
    }
    if found is Some(_) || next.is_empty() {
      return found
    }
    frontier = next
  }
  None
}

///|
fn Partition::consume(self : Partition, name : String, reader : Int32) -> Unit {
  if !self.consumers.contains(name) {
    self.consumers[name] = {}
  }
  self.consumers[name][reader] = true
}

///|
fn Partition::split_weight(
  self : Partition,
  name : String,
  axis : Int32,
  reader : Int32,
) -> Unit raise @mtc.InputError {
  let net = self.plan.net
  let ranks = self.plan.group.nb_rank
  guard net.weights.get(name) is Some(w) &&
    axis >= 0 &&
    axis < w.shape.length() &&
    w.shape[axis] > 0 &&
    w.shape[axis] % ranks == 0 else {
    raise @mtc.InvalidInput(
      "\{name}: expected an initializer with axis \{axis} divisible by \{ranks}",
    )
  }
  guard self.axes.get(name).unwrap_or(axis) == axis else {
    raise @mtc.InvalidInput("\{name}: conflicting partition axes")
  }
  self.axes[name] = axis
  self.consume(name, reader)
}

///|
fn int_attr(node : @onnx.Node, key : String) -> Int32? raise @mtc.InputError {
  for a in node.attributes {
    if a.name == key {
      if a.kind == "int" &&
        a.value is Number(value, ..) &&
        value.to_int().to_double() == value {
        return Some(value.to_int())
      }
      raise @mtc.InvalidInput("\{node.label()}: expected integer \{key}")
    }
  }
  None
}

///|
// Keep scalar scales and zero-points intact. For blocked weights split the
// scale matrix on the corresponding axis, including FP8 -> FP4 scale chains.
fn Partition::quantization(
  self : Partition,
  dq : @onnx.Node,
  axis : Int32,
) -> Unit raise @mtc.InputError {
  let net = self.plan.net
  for i in 1..<dq.inputs.length() {
    let name = dq.inputs[i]
    if name.is_empty() {
      continue
    }
    let (source, reader) = if net.writers.get(name) is Some(inner) &&
      inner.op == "DequantizeLinear" &&
      inner.inputs.length() >= 2 {
      for j in 1..<inner.inputs.length() {
        if inner.inputs[j].is_empty() {
          continue
        }
        guard net.weights.get(inner.inputs[j]) is Some(w) &&
          w.shape.all(d => d == 1) else {
          raise @mtc.InvalidInput(
            "\{name}: expected scalar second-level scale and zero-point",
          )
        }
      }
      self.consume(name, dq.index)
      (inner.inputs[0], inner.index)
    } else {
      (name, dq.index)
    }
    guard net.weights.get(source) is Some(scale) else {
      raise @mtc.InvalidInput(
        "expected a constant scale or zero-point for \{name}",
      )
    }
    if scale.shape.all(d => d == 1) {
      continue
    }
    if scale.shape.length() == 1 {
      let dim = int_attr(dq, "axis").unwrap_or(1)
      guard dim >= -2 && dim < 2 else {
        raise @mtc.InvalidInput("invalid quantization axis for \{name}")
      }
      if (dim + 2) % 2 == axis {
        self.split_weight(source, 0, reader)
      }
    } else {
      guard scale.shape.length() == 2 else {
        raise @mtc.InvalidInput("invalid scale shape for \{name}")
      }
      if scale.shape[axis] > 1 {
        self.split_weight(source, axis, reader)
      }
    }
  }
}

///|
fn Partition::projection(
  self : Partition,
  matmul : @onnx.Node,
  column~ : Bool,
) -> Unit raise @mtc.InputError {
  guard matmul.inputs.length() == 2 && matmul.outputs.length() == 1 else {
    raise @mtc.InvalidInput("invalid projection \{matmul.label()}")
  }
  let net = self.plan.net
  let mut reader = matmul.index
  let mut name = matmul.inputs[1]
  let mut axis = if column { 1 } else { 0 }
  if net.op(name, "Transpose", 1) is Some(transpose) {
    let mut swap = true
    for a in transpose.attributes {
      if a.name != "perm" {
        continue
      }
      let perm : Array[Int32] = @json.from_json(a.value) catch {
        _ => raise @mtc.InvalidInput("invalid permutation for \{name}")
      }
      guard perm == [1, 0] || perm == [0, 1] else {
        raise @mtc.InvalidInput("expected a matrix transpose for \{name}")
      }
      swap = perm[0] == 1
    }
    if swap {
      axis = 1 - axis
    }
    self.consume(name, reader)
    name = transpose.inputs[0]
    reader = transpose.index
  }
  if net.writers.get(name) is Some(dq) &&
    dq.op == "DequantizeLinear" &&
    dq.inputs.length() >= 2 {
    self.consume(name, reader)
    self.quantization(dq, axis)
    name = dq.inputs[0]
    reader = dq.index
  }
  guard net.weights.get(name) is Some(w) && w.shape.length() == 2 else {
    raise @mtc.InvalidInput("expected a constant matrix for \{matmul.label()}")
  }
  self.split_weight(name, axis, reader)
  if !column && !self.plan.chains.contains(matmul.outputs[0]) {
    self.plan.collective(matmul.outputs[0], "all_reduce")
  }
}

///|
// In a gated MLP the first multiplication implements SiLU. The second
// multiplication can have the gate and up projections in either order.
fn Partition::gated_mlp(
  self : Partition,
  sigmoid : @onnx.Node,
) -> Unit raise @mtc.InputError {
  let net = self.plan.net
  guard sigmoid.inputs.length() == 1 && sigmoid.outputs.length() == 1 else {
    return
  }
  let gate_value = sigmoid.inputs[0]
  let s = sigmoid.outputs[0]
  for silu in net.readers.get(s).unwrap_or([]) {
    guard silu.op == "Mul" &&
      silu.inputs.length() == 2 &&
      silu.inputs.contains(gate_value) &&
      silu.outputs.length() == 1 else {
      continue
    }
    let activation = silu.outputs[0]
    for hidden in net.readers.get(activation).unwrap_or([]) {
      guard hidden.op == "Mul" &&
        hidden.inputs.length() == 2 &&
        hidden.outputs.length() == 1 else {
        continue
      }
      let up_value = if hidden.inputs[0] == activation {
        hidden.inputs[1]
      } else {
        hidden.inputs[0]
      }
      guard net.nearby(gate_value, "MatMul", upstream=true) is Some(gate) &&
        net.nearby(up_value, "MatMul", upstream=true) is Some(up) &&
        gate.index != up.index &&
        net.nearby(hidden.outputs[0], "MatMul", upstream=false) is Some(down) else {
        continue
      }
      self.projection(gate, column=true)
      self.projection(up, column=true)
      self.projection(down, column=false)
    }
  }
}

///|
fn Partition::cache(
  self : Partition,
  name : String,
) -> Unit raise @mtc.InputError {
  guard !name.is_empty() &&
    self.plan.net.ports.get(name) is Some(port) &&
    port.shape is Some(shape) &&
    shape.length() >= 3 &&
    shape[2] is Fixed(n) else {
    return
  }
  let ranks = self.plan.group.nb_rank
  guard n > 0 && n % ranks == 0 else {
    raise @mtc.InvalidInput(
      "\{name}: cache head count must divide evenly across ranks",
    )
  }
  let dims = shape.iter().collect()
  dims[2] = Fixed(n / ranks)
  self.specs[name] = @mtc.spec(name, port.dtype, dims)
}

///|
fn Partition::attention(
  self : Partition,
  node : @onnx.Node,
) -> Unit raise @mtc.InputError {
  let net = self.plan.net
  let ranks = self.plan.group.nb_rank
  let changes : Map[String, @onnx.AttributeValue] = Map([])
  for key in ["num_q_heads", "num_kv_heads"] {
    guard int_attr(node, key) is Some(n) && n > 0 && n % ranks == 0 else {
      raise @mtc.InvalidInput(
        "\{node.label()}: \{key} must be positive and divisible by \{ranks}",
      )
    }
    changes[key] = Integer((n / ranks).to_int64())
  }
  self.attributes[node.index] = changes
  guard !node.inputs.is_empty() && !node.outputs.is_empty() else {
    raise @mtc.InvalidInput("missing inputs or outputs for \{node.label()}")
  }
  let concat = net.nearby(node.inputs[0], "Concat", upstream=true, depth=2)
  let source = concat.unwrap_or(node)
  guard source.inputs.length() >= 3 else {
    raise @mtc.InvalidInput("expected query, key and value projections")
  }
  for i in 0..<3 {
    guard net.nearby(source.inputs[i], "MatMul", upstream=true) is Some(input) else {
      raise @mtc.InvalidInput(
        "\{node.label()}: missing projection for \{source.inputs[i]}",
      )
    }
    self.projection(input, column=true)
  }
  guard net.nearby(node.outputs[0], "MatMul", upstream=false) is Some(output) else {
    raise @mtc.InvalidInput("\{node.label()}: missing output projection")
  }
  self.projection(output, column=false)
  let past = if concat is Some(_) { 1 } else { 3 }
  if node.inputs.length() > past {
    self.cache(node.inputs[past])
  }
  if node.outputs.length() > 1 {
    self.cache(node.outputs[1])
  }
}

///|
/// Plan weight slices and sum reductions for gated MLPs and AttentionPlugin.
/// Matrix layout follows actual Transpose nodes, including quantized graphs.
pub fn tensor_plan(
  model : @onnx.Model,
  hints : Hints,
) -> TensorPlan raise @mtc.InputError {
  hints.validate()
  guard hints.parallelism == "TP" else {
    raise @mtc.InvalidInput("expected TP hints")
  }
  let net = topology(model)
  let plan : Plan = {
    net,
    group: hints.dist_collectives,
    chains: {},
    serial: 0,
  }
  let split : Partition = {
    plan,
    axes: {},
    consumers: {},
    attributes: {},
    specs: {},
  }
  for node in net.graph.nodes {
    match node.op {
      "AttentionPlugin" => split.attention(node)
      "Sigmoid" => split.gated_mlp(node)
      _ => ()
    }
  }
  guard !split.axes.is_empty() else {
    raise @mtc.InvalidInput("no shardable gated MLP or AttentionPlugin found")
  }
  for name, consumers in split.consumers {
    guard net.readers
      .get(name)
      .unwrap_or([])
      .all(n => consumers.contains(n.index)) &&
      !net.graph.outputs.any(p => p.name == name) &&
      !net.graph.inputs.any(p => p.name == name) else {
      raise @mtc.InvalidInput(
        "partitioned weight \{name} is shared outside the selected projections",
      )
    }
  }
  let edited = plan.apply(model, attributes=split.attributes)
  let result = if split.specs.is_empty() {
    edited
  } else {
    edited.annotate(split.specs.values().collect())
  }
  { ranks: plan.group.nb_rank, model: result, axes: split.axes, }
}

// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's ShardableTensor. Collect all edge operations
// before rewriting so that shared values are updated in one sorted graph.

///|
priv struct Operation {
  op : String
  attrs : Map[String, @onnx.AttributeValue]
}

///|
priv struct Plan {
  net : Topology
  group : Collective
  chains : Map[String, Array[Operation]]
  mut serial : Int32
}

///|
fn Plan::fresh(self : Plan) -> String {
  let mut value = "shard_\{self.serial}"
  while self.net.names.contains(value) {
    self.serial += 1
    value = "shard_\{self.serial}"
  }
  self.serial += 1
  self.net.names[value] = true
  value
}

///|
fn Plan::add(self : Plan, name : String, op : Operation) -> Unit {
  if !self.chains.contains(name) {
    self.chains[name] = []
  }
  self.chains[name].push(op)
}

///|
fn Plan::collective(
  self : Plan,
  name : String,
  kind : String,
  axis~ : Int32 = 0,
  rank? : Int32,
) -> Unit raise @mtc.InputError {
  let actual = self.net.rank(name)
  guard self.net.names.contains(name) &&
    (actual is None || rank is None || rank == actual) else {
    raise @mtc.InvalidInput("missing tensor or rank mismatch for '\{name}'")
  }
  let rank = if rank is Some(_) { rank } else { actual }
  guard valid_axis(axis, rank) else {
    raise @mtc.InvalidInput("invalid collective axis \{axis} for '\{name}'")
  }
  let swap : Operation? = if axis == 0 {
    None
  } else {
    guard rank is Some(n) else {
      raise @mtc.InvalidInput(
        "provide the rank of '\{name}' for a nonzero collective axis",
      )
    }
    let perm = ReadOnlyArray::makei(n, i => {
      if i == 0 {
        axis.to_int64()
      } else if i == axis {
        0L
      } else {
        i.to_int64()
      }
    })
    Some({ op: "Transpose", attrs: { "perm": Integers(perm) }, })
  }
  if swap is Some(step) {
    self.add(name, step)
  }
  let reduce = match kind {
    "all_gather" => "none"
    "all_reduce" => "sum"
    _ => self.group.reduce_op
  }
  self.add(name, {
    op: "DistCollective",
    attrs: {
      "collective_operation": Text(kind),
      "reduce_op": Text(reduce),
      "nb_rank": Integer(self.group.nb_rank.to_int64()),
      "group_size": Integer(self.group.group_size.to_int64()),
      "root": Integer(self.group.root.to_int64()),
      "groups": Integers(
        ReadOnlyArray::from_array(self.group.groups.map(i => i.to_int64())),
      ),
    },
  })
  if swap is Some(step) {
    self.add(name, step)
  }
}

///|
fn Plan::apply(
  self : Plan,
  model : @onnx.Model,
  attributes~ : Map[Int32, Map[String, @onnx.AttributeValue]] = {},
) -> @onnx.Model raise @mtc.InputError {
  let inputs = Map([])
  let outputs = Map([])
  let additions = []
  for original, chain in self.chains {
    // Keep graph output names stable. At a producer, split its write.
    // At a model input, redirect its readers to the end of the chain.
    let produced = self.net.writers.contains(original)
    let mut head = original
    if produced {
      head = self.fresh()
      outputs[original] = head
    } else {
      guard self.net.graph.inputs.any(p => p.name == original) ||
        self.net.weights.contains(original) else {
        raise @mtc.InvalidInput("missing collective source: \{original}")
      }
    }
    for i, step in chain {
      let tail = if produced && i == chain.length() - 1 {
        original
      } else {
        self.fresh()
      }
      additions.push(@onnx.NodeSpec::{
        op: step.op,
        domain: "",
        name: self.fresh(),
        inputs: [head],
        outputs: [tail],
        attributes: step.attrs,
      })
      head = tail
    }
    if !produced {
      inputs[original] = head
    }
  }
  model.rewrite(
    additions,
    rename_inputs=inputs,
    rename_outputs=outputs,
    attributes~,
    clear_values=true,
  )
}

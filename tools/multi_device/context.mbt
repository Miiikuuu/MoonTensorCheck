// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/multi_device/subtool/shard.py. Resolve
// hints against the original graph, then batch the collective operations.

///|
fn Plan::fuse(
  self : Plan,
  layer : Attention,
  replacement : FusedAttention,
  added : Array[@onnx.NodeSpec],
  remove : Array[Int32],
) -> Unit raise @mtc.InputError {
  let args = []
  for
    (name, order) in [
      (layer.score.inputs[0], replacement.q_shuffle),
      (layer.score.inputs[1], replacement.k_shuffle),
      (layer.v, replacement.v_shuffle),
    ] {
    if order is Some(perm) && !perm.is_empty() {
      guard self.net.rank(name).unwrap_or(perm.length()) == perm.length() else {
        raise @mtc.InvalidInput("shuffle rank mismatch for \{name}")
      }
      let output = self.fresh()
      added.push({
        op: "Transpose",
        name: self.fresh(),
        domain: "",
        inputs: [name],
        outputs: [output],
        attributes: {
          "perm": Integers(
            ReadOnlyArray::from_array(perm.map(i => i.to_int64())),
          ),
        },
      })
      args.push(output)
    } else {
      args.push(name)
    }
  }
  for node in [layer.score, layer.softmax, layer.product] {
    remove.push(node.index)
  }
  added.push({
    op: "Attention",
    name: self.fresh(),
    domain: "",
    inputs: args,
    outputs: [layer.product.outputs[0]],
    attributes: {
      "is_causal": Integer(if replacement.is_causal { 1L } else { 0L }),
      "scale": Float32(1.0),
      "TRT_decomposable": Integer(0L),
      "nb_rank": Integer(replacement.nb_rank.to_int64()),
    },
  })
}

///|
fn Plan::scatter(
  self : Plan,
  tensor : ShardTensor,
) -> Unit raise @mtc.InputError {
  guard self.net.graph.inputs.any(p => p.name == tensor.name) else {
    raise @mtc.InvalidInput("expected a graph input to shard: \{tensor.name}")
  }
  if self.net.ports.get(tensor.name) is Some(port) &&
    port.shape is Some(shape) &&
    tensor.seq_len_idx < shape.length() &&
    shape[tensor.seq_len_idx] is Fixed(n) {
    guard n > 0 && n % self.group.nb_rank == 0 else {
      raise @mtc.InvalidInput(
        "sequence axis of \{tensor.name} must divide evenly across ranks",
      )
    }
  }
  self.collective(
    tensor.name,
    "reduce_scatter",
    axis=tensor.seq_len_idx,
    rank?=tensor.rank,
  )
}

///|
/// Insert reduce-scatter and all-gather operations around attention. Model
/// I/O names are preserved, including outputs of a fused attention block.
pub fn context_shard(
  model : @onnx.Model,
  hints : Hints,
  pattern~ : Int32 = 0,
) -> @onnx.Model raise @mtc.InputError {
  hints.validate()
  guard hints.parallelism == "CP" else {
    raise @mtc.InvalidInput("expected CP hints")
  }
  let net = topology(model)
  let plan : Plan = {
    net,
    group: hints.dist_collectives,
    chains: {},
    serial: 0,
  }
  let matches = net.attention(pattern)
  let by_query = Map([])
  for layer in matches {
    if !by_query.contains(layer.q) {
      by_query[layer.q] = []
    }
    by_query[layer.q].push(layer)
  }
  let offsets = Map([])
  let additions = []
  let remove = []
  let mut full_queries = false
  let gathered = Map([])
  for tensor in hints.inputs {
    plan.scatter(tensor)
  }
  for want in hints.attention_layers {
    let index = offsets.get(want.q).unwrap_or(0)
    guard by_query.get(want.q) is Some(options) && index < options.length() else {
      raise @mtc.InvalidInput("no matching attention block for query \{want.q}")
    }
    offsets[want.q] = index + 1
    let layer = options[index]
    full_queries = full_queries || want.gather_q
    if want.replace is Some(fused) {
      plan.fuse(layer, fused, additions, remove)
      continue
    }
    let q = layer.score.inputs[0]
    let k = layer.score.inputs[1]
    for
      (name, enable, axis, rank) in [
        (q, want.gather_q, 0, None),
        (k, want.gather_kv, hints.k_seq_len_idx, hints.kv_rank),
        (layer.v, want.gather_kv, hints.v_seq_len_idx, hints.kv_rank),
      ] {
      if !enable {
        continue
      }
      if gathered.get(name) is Some(prev) {
        guard prev == axis else {
          raise @mtc.InvalidInput("inconsistent gather axes for \{name}")
        }
        continue
      }
      gathered[name] = axis
      plan.collective(name, "all_gather", axis~, rank?)
    }
    full_queries = full_queries || (want.gather_kv && (q == k || q == layer.v))
  }
  if !full_queries {
    for tensor in hints.outputs {
      guard net.graph.outputs.any(p => p.name == tensor.name) else {
        raise @mtc.InvalidInput(
          "expected a graph output to gather: \{tensor.name}",
        )
      }
      plan.collective(
        tensor.name,
        "all_gather",
        axis=tensor.seq_len_idx,
        rank?=tensor.rank,
      )
    }
  }
  guard !additions.is_empty() || !plan.chains.is_empty() else {
    raise @mtc.InvalidInput(
      "no shardable attention or boundaries were selected",
    )
  }
  let edited = if additions.is_empty() {
    model
  } else {
    model.rewrite(additions, remove~)
  }
  plan.apply(edited)
}

// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/multi_device/multi_device.py. Preserve
// explicit nulls and class tags when exchanging hints with Python.

///|
/// Communication group shared by all collective nodes in a model.
#derive(ToJson, FromJson)
pub struct Collective {
  group_size : Int32
  root : Int32
  nb_rank : Int32
  reduce_op : String
  groups : Array[Int32]
  polygraphy_class : String
}

///|
/// Sequence axis and optional rank of a model boundary.
#derive(FromJson)
pub struct ShardTensor {
  name : String
  seq_len_idx : Int32
  rank : Int32?
  polygraphy_class : String
}

///|
/// Replacement of an attention pattern with an Attention operation.
#derive(FromJson)
pub struct FusedAttention {
  is_causal : Bool
  q_shuffle : Array[Int32]?
  k_shuffle : Array[Int32]?
  v_shuffle : Array[Int32]?
  nb_rank : Int32
  polygraphy_class : String
}

///|
/// Per-attention instructions keyed by query tensor name.
#derive(FromJson)
pub struct AttentionHint {
  q : String
  gather_kv : Bool
  gather_q : Bool
  replace : FusedAttention?
  polygraphy_class : String
}

///|
/// Polygraphy-compatible context parallel (CP) or tensor parallel (TP) hints.
#derive(FromJson)
pub struct Hints {
  parallelism : String
  attention_layers : Array[AttentionHint]
  dist_collectives : Collective
  inputs : Array[ShardTensor]
  outputs : Array[ShardTensor]
  k_seq_len_idx : Int32
  v_seq_len_idx : Int32
  kv_rank : Int32?
  polygraphy_class : String
}

///|
fn[T : ToJson] nullable(value : T?) -> Json {
  match value {
    Some(v) => @json.to_json(v)
    None => Json::null()
  }
}

///|
pub impl ToJson for ShardTensor with fn to_json(self) {
  {
    "name": @json.to_json(self.name),
    "seq_len_idx": @json.to_json(self.seq_len_idx),
    "rank": nullable(self.rank),
    "polygraphy_class": @json.to_json(self.polygraphy_class),
  }
}

///|
pub impl ToJson for FusedAttention with fn to_json(self) {
  {
    "is_causal": @json.to_json(self.is_causal),
    "q_shuffle": nullable(self.q_shuffle),
    "k_shuffle": nullable(self.k_shuffle),
    "v_shuffle": nullable(self.v_shuffle),
    "nb_rank": @json.to_json(self.nb_rank),
    "polygraphy_class": @json.to_json(self.polygraphy_class),
  }
}

///|
pub impl ToJson for AttentionHint with fn to_json(self) {
  {
    "q": @json.to_json(self.q),
    "gather_kv": @json.to_json(self.gather_kv),
    "gather_q": @json.to_json(self.gather_q),
    "replace": nullable(self.replace),
    "polygraphy_class": @json.to_json(self.polygraphy_class),
  }
}

///|
pub impl ToJson for Hints with fn to_json(self) {
  {
    "parallelism": @json.to_json(self.parallelism),
    "attention_layers": @json.to_json(self.attention_layers),
    "dist_collectives": @json.to_json(self.dist_collectives),
    "inputs": @json.to_json(self.inputs),
    "outputs": @json.to_json(self.outputs),
    "k_seq_len_idx": @json.to_json(self.k_seq_len_idx),
    "v_seq_len_idx": @json.to_json(self.v_seq_len_idx),
    "kv_rank": nullable(self.kv_rank),
    "polygraphy_class": @json.to_json(self.polygraphy_class),
  }
}

///|
fn valid_axis(axis : Int32, rank : Int32?) -> Bool {
  axis >= 0 && (rank is None || (rank is Some(n) && n > axis && n <= 1024))
}

///|
fn validate_permutation(items : Array[Int32]) -> Unit raise @mtc.InputError {
  let seen = Map([])
  for x in items {
    guard x >= 0 && x < items.length() && !seen.contains(x) else {
      raise @mtc.InvalidInput("expected a shuffle permutation")
    }
    seen[x] = true
  }
}

///|
fn Hints::validate(self : Hints) -> Unit raise @mtc.InputError {
  let group = self.dist_collectives
  guard self.polygraphy_class == "ShardHints" &&
    self.parallelism is ("CP" | "TP") &&
    group.polygraphy_class == "DistCollective" &&
    group.nb_rank > 0 &&
    group.group_size >= 0 &&
    group.root >= -1 &&
    group.groups.all(x => x >= 0) &&
    group.reduce_op is ("sum" | "prod" | "min" | "max" | "avg") else {
    raise @mtc.InvalidInput("invalid parallelism or collective settings")
  }
  guard valid_axis(self.k_seq_len_idx, self.kv_rank) &&
    valid_axis(self.v_seq_len_idx, self.kv_rank) else {
    raise @mtc.InvalidInput("invalid KV sequence axis or rank")
  }
  for list in [self.inputs, self.outputs] {
    let seen = Map([])
    for item in list {
      guard item.polygraphy_class == "ShardTensor" &&
        !item.name.is_blank() &&
        !seen.contains(item.name) &&
        valid_axis(item.seq_len_idx, item.rank) else {
        raise @mtc.InvalidInput(
          "invalid or duplicate shard tensor \{item.name}",
        )
      }
      seen[item.name] = true
    }
  }
  for layer in self.attention_layers {
    guard layer.polygraphy_class == "AttentionLayerHint" && !layer.q.is_blank() else {
      raise @mtc.InvalidInput("invalid attention hint")
    }
    if layer.replace is Some(fused) {
      guard fused.polygraphy_class == "FusedAttention" &&
        fused.nb_rank == group.nb_rank else {
        raise @mtc.InvalidInput("invalid fused attention hint")
      }
      for order in [fused.q_shuffle, fused.k_shuffle, fused.v_shuffle] {
        if order is Some(items) {
          validate_permutation(items)
        }
      }
    }
  }
}

///|
/// Load the JSON form accepted by Polygraphy's multi-device sharder.
pub fn parse(text : String) -> Hints raise @mtc.InputError {
  let document = @json.parse(text, reject_duplicate_keys=true) catch {
    e => raise @mtc.InvalidInput("invalid sharding hints: \{e}")
  }
  // Polygraphy writes explicit nulls where derived optional fields in
  // MoonBit use an absent property.
  fn optional(obj : Json, key : String) -> Unit {
    if obj is Object(fields) && fields.get(key) is Some(Null) {
      fields.remove(key)
    }
  }
  if document is Object(fields) {
    optional(document, "kv_rank")
    for key in ["inputs", "outputs", "attention_layers"] {
      if fields.get(key) is Some(Array(items)) {
        for item in items {
          optional(item, "rank")
          optional(item, "replace")
          if item is Object(layer) && layer.get("replace") is Some(fused) {
            for name in ["q_shuffle", "k_shuffle", "v_shuffle"] {
              optional(fused, name)
            }
          }
        }
      }
    }
  }
  let hints : Hints = @json.from_json(document) catch {
    e => raise @mtc.InvalidInput("invalid sharding hints: \{e}")
  }
  hints.validate()
  hints
}

///|
/// Infer attention dependencies and sequence dimensions. Use pattern 0
/// for MatMul → Softmax → MatMul, or 1 for the split query/key scaling form.
pub fn suggest(
  model : @onnx.Model,
  parallelism~ : String = "CP",
  ranks~ : Int32 = 1,
  group_size~ : Int32 = 0,
  root~ : Int32 = -1,
  groups~ : Array[Int32] = [],
  reduce_op~ : String = "max",
  pattern~ : Int32 = 0,
  suggest_io~ : Bool = true,
  i_idx~ : Int32 = 0,
  o_idx~ : Int32 = 0,
  k_idx~ : Int32 = 0,
  v_idx~ : Int32 = 0,
  i_rank? : Int32,
  o_rank? : Int32,
  kv_rank? : Int32,
  fused~ : Bool = false,
  is_causal~ : Bool = false,
  q_shuffle? : Array[Int32],
  k_shuffle? : Array[Int32],
  v_shuffle? : Array[Int32],
) -> Hints raise @mtc.InputError {
  let net = topology(model)
  let matches = net.attention(pattern)
  let mut rank = kv_rank
  if matches is [layer, ..] {
    if net.rank(layer.k) is Some(n) {
      rank = Some(n)
    } else if net.rank(layer.v) is Some(n) {
      rank = Some(n)
    }
  }
  let replace : FusedAttention? = if fused {
    Some({
      is_causal,
      q_shuffle,
      k_shuffle,
      v_shuffle,
      nb_rank: ranks,
      polygraphy_class: "FusedAttention",
    })
  } else {
    None
  }
  let hints : Hints = {
    parallelism,
    attention_layers: matches.map(a => {
      q: a.q,
      gather_kv: !fused,
      gather_q: false,
      replace,
      polygraphy_class: "AttentionLayerHint",
    }),
    dist_collectives: {
      group_size,
      root,
      nb_rank: ranks,
      reduce_op,
      groups,
      polygraphy_class: "DistCollective",
    },
    inputs: if suggest_io {
      net.boundaries(matches, inputs=true, axis=i_idx, i_rank)
    } else {
      []
    },
    outputs: if suggest_io {
      net.boundaries(matches, inputs=false, axis=o_idx, o_rank)
    } else {
      []
    },
    k_seq_len_idx: k_idx,
    v_seq_len_idx: v_idx,
    kv_rank: rank,
    polygraphy_class: "ShardHints",
  }
  hints.validate()
  hints
}

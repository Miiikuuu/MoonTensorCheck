// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's SparsityPruner and WeightStripper. Resolve
// the reduction axis using the rank of each initializer and the actual
// ONNX permutation at each Transpose.

///|
priv struct WeightPaths {
  axes : Map[String, Int32]
  strip : Map[String, Bool]
}

///|
fn transposed(n : Node, key : String) -> Bool {
  n.attributes.any(a => a.name == key && a.value is Number(1.0, ..))
}

///|
fn map_axis(
  transpose : Node,
  axis : Int32,
  rank : Int32,
) -> Int32 raise @mtc.InputError {
  guard axis >= 0 && axis < rank else { return -1 }
  for attr in transpose.attributes {
    if attr.name != "perm" {
      continue
    }
    guard attr.value is Array(values) && values.length() == rank else {
      raise @mtc.InvalidInput(
        "\{transpose.label()}: invalid transpose permutation",
      )
    }
    let seen = FixedArray::make(rank, false)
    let mut mapped = -1
    for i, item in values {
      guard item is Number(k, ..) &&
        k >= 0 &&
        k < rank.to_double() &&
        k.to_int().to_double() == k &&
        !seen[k.to_int()] else {
        raise @mtc.InvalidInput("\{transpose.label()}: invalid transpose axis")
      }
      seen[k.to_int()] = true
      if i == axis {
        mapped = k.to_int()
      }
    }
    return mapped
  }
  rank - axis - 1
}

///|
priv struct WeightSearch {
  graph : GraphInfo
  weights : Map[String, Weight]
  producer : Map[String, Int32]
  paths : WeightPaths
}

///|
fn WeightSearch::record(
  self : WeightSearch,
  input : String,
  axis? : Int32,
  min_items~ : Int32 = 1,
) -> Unit raise @mtc.InputError {
  let mut key = input
  let permutations = []
  let mut steps = 0
  while self.producer.get(key) is Some(index) {
    let parent = self.graph.nodes[index]
    guard !parent.inputs.is_empty() else { return }
    match parent.op {
      "Transpose" => permutations.push(parent)
      "QuantizeLinear"
      | "DequantizeLinear"
      | "TRT_FP8QuantizeLinear"
      | "TRT_FP8DequantizeLinear"
      | "Cast"
      | "Identity" => ()
      _ => return
    }
    steps += 1
    guard steps <= self.graph.nodes.length() else {
      raise @mtc.InvalidInput("cycle while tracing weight \{input}")
    }
    key = parent.inputs[0]
  }
  guard self.weights.get(key) is Some(weight) else { return }
  let count = @mtc.element_count(weight.name, weight.shape)
  if count >= min_items &&
    weight.dtype != "uint8" &&
    @mtc.DataType::parse(weight.dtype) is Some(_) {
    self.paths.strip[key] = true
  }
  guard axis is Some(requested) else { return }
  let rank = weight.shape.length()
  let mut dim = if requested < 0 { rank + requested } else { requested }
  for transpose in permutations {
    dim = map_axis(transpose, dim, rank)
  }
  // A shared weight used along different axes cannot safely be pruned
  // using a single 2:4 pattern. Keep it and report the conflict.
  if self.paths.axes.get(key) is Some(prior) && prior != dim {
    self.paths.axes[key] = -2
  } else {
    self.paths.axes[key] = dim
  }
}

///|
fn Model::weight_paths(self : Model) -> WeightPaths raise @mtc.InputError {
  let deps = self.dependencies()
  let search : WeightSearch = {
    graph: self.info,
    weights: Map([]),
    producer: deps.producer,
    paths: { axes: Map([]), strip: Map([]), },
  }
  for w in self.info.initializers {
    search.weights[w.name] = w
  }
  for node in self.info.nodes {
    let inputs = node.inputs
    if inputs.is_empty() {
      continue
    }
    if !node.domain.is_empty() {
      for name in inputs {
        search.record(name, min_items=1024)
      }
      continue
    }
    match node.op {
      "Conv" | "ConvTranspose" if inputs.length() >= 2 => {
        if node.op == "Conv" {
          search.record(inputs[1], axis=1)
        } else {
          search.record(inputs[1])
        }
        if inputs.length() >= 3 {
          search.record(inputs[2])
        }
      }
      "MatMul" if inputs.length() >= 2 => {
        search.record(inputs[0], axis=-1)
        search.record(inputs[1], axis=-2)
      }
      "Gemm" if inputs.length() >= 2 => {
        search.record(
          inputs[0],
          axis=if transposed(node, "transA") { 0 } else { 1 },
        )
        search.record(
          inputs[1],
          axis=if transposed(node, "transB") { 1 } else { 0 },
        )
        if inputs.length() >= 3 {
          search.record(inputs[2])
        }
      }
      "Gather" | "Slice" => search.record(inputs[0], min_items=1024)
      _ => ()
    }
  }
  search.paths
}

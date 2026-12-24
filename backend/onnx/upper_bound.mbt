// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/onnx/util.py and loader.py. Track the
// first occurrence of each symbolic dimension and constrain the producing
// value without changing any existing consumer or graph output name.

///|
fn Model::value_info(self : Model) -> Map[String, TensorInfo] {
  let ports = Map([])
  for group in [self.info.values, self.info.inputs, self.info.outputs] {
    for port in group {
      ports[port.name] = port
    }
  }
  ports
}

///|
fn new_dimension(port : TensorInfo?, known : Map[String, Bool]) -> Bool {
  guard port is Some(info) && info.shape is Some(shape) else { return true }
  let mut found = false
  for axis in shape {
    if axis is Symbol(symbol) && !known.contains(symbol) {
      known[symbol] = true
      found = true
    }
  }
  found
}

///|
fn Model::shape_controls(
  self : Model,
  ports : Map[String, TensorInfo],
  graph : Dependencies,
  order : ArrayView[Int32],
) -> Array[String] {
  let known = Map([])
  for port in self.info.inputs {
    ignore(new_dimension(Some(port), known))
  }
  let found = Map([])
  let names = []
  for id in order {
    let node = self.info.nodes[id]
    let mut introduced = false
    for name in node.outputs {
      if !name.is_empty() && new_dimension(ports.get(name), known) {
        introduced = true
      }
    }
    if !introduced || !node.domain.is_empty() {
      continue
    }
    let slot = match node.op {
      "Range" | "Pad" | "Tile" | "Expand" => 1
      "Resize" => 3
      _ => continue
    }
    guard slot < node.inputs.length() else { continue }
    let name = node.inputs[slot]
    guard !found.contains(name) && graph.producer.get(name) is Some(index) else {
      continue
    }
    let producer = self.info.nodes[index]
    if producer.domain.is_empty() && producer.op is ("Min" | "Constant") {
      continue
    }
    found[name] = true
    names.push(name)
  }
  names
}

///|
/// Find runtime values that control newly introduced output dimensions on
/// Range, Pad, Resize, Tile and Expand. Inspect the top-level graph in
/// dependency order after shape inference and constant folding. Direct
/// graph inputs, initializers, Constant and previously bounded values are skipped.
pub fn Model::unbounded_dds_tensors(
  self : Model,
) -> Array[String] raise @mtc.InputError {
  let graph = self.dependencies()
  self.shape_controls(
    self.value_info(),
    graph,
    self.topological_order(graph)[:],
  )
}

///|
// A single scalar broadcasts over the whole tensor. Use one element for
// a vector shape control to match the form exported by Polygraphy.
fn bound_initializer(
  name : String,
  port : TensorInfo,
  value : Int64,
  opset : Int32,
) -> Value raise @mtc.InputError {
  guard @mtc.DataType::parse(port.dtype) is Some(dtype) && dtype != Boolean else {
    raise @mtc.InvalidInput(
      "\{port.name}: upper bound needs a numeric ONNX tensor",
    )
  }
  let minimum = match dtype {
    F16 | F32 | F64 => 8
    BF16 => 13
    _ => 12
  }
  guard opset >= minimum else {
    raise @mtc.InvalidInput(
      "\{port.name}: \{port.dtype} Min requires ONNX opset >= \{minimum}",
    )
  }
  let shape : ReadOnlyArray[Int32] = if port.shape is Some(dims) &&
    dims.length() == 1 {
    [1]
  } else {
    []
  }
  let tensor = if dtype is (I64 | U64) {
    guard dtype != U64 || value >= 0L else {
      raise @mtc.InvalidInput("\{port.name}: negative uint64 upper bound")
    }
    let out = @buffer.Buffer(capacity=8)
    out.write_int64_le(value)
    @mtc.PackedTensor::new(out.to_bytes(), name~, shape~, dtype~)
  } else {
    let number = value.to_double()
    guard dtype.accepts(number) else {
      raise @mtc.InvalidInput(
        "\{port.name}: upper bound out of range for \{port.dtype}",
      )
    }
    if dtype.is_floating() &&
      (
        number < -9007199254740991.0 ||
        number > 9007199254740991.0 ||
        dtype.round_float(number) != number
      ) {
      raise @mtc.InvalidInput(
        "\{port.name}: upper bound not exact in \{port.dtype}",
      )
    }
    @mtc.PackedTensor::from_tensor({
      name,
      shape,
      dtype: port.dtype,
      data: [number],
    })
  }
  initializer(tensor)
}

///|
/// Insert broadcast Min operators on selected top-level node outputs.
/// The empty key supplies a default for unbounded data-dependent sizes.
/// A named limit overrides the default and can also target another produced
/// tensor. The clamped value is visible to all consumers. Choose bounds that
/// match the valid input domain, since clipping changes model results.
pub fn Model::set_upper_bound(
  self : Model,
  upper_bounds : Map[String, Int64],
) -> Model raise @mtc.InputError {
  guard !upper_bounds.is_empty() else {
    raise @mtc.InvalidInput("expected at least one ONNX upper bound")
  }
  let names = Map([])
  let graph = self.dependencies(reserved=names)
  let order = self.topological_order(graph)
  let ports = self.value_info()
  let limits = Map([])
  if upper_bounds.get("") is Some(limit) {
    for name in self.shape_controls(ports, graph, order[:]) {
      limits[name] = limit
    }
  }
  for name, limit in upper_bounds {
    if !name.is_empty() {
      guard graph.producer.contains(name) else {
        raise @mtc.InvalidInput(
          "\{name}: expected an ONNX node output for an upper bound",
        )
      }
      limits[name] = limit
    }
  }
  if limits.is_empty() {
    return self
  }
  guard self.info.opsets.search_by(o => o.domain.is_empty()) is Some(idx) else {
    raise @mtc.InvalidInput("expected an ONNX default-domain opset for Min")
  }
  let opset = self.info.opsets[idx].version
  for key in graph.producer.keys() {
    names[key] = true
  }
  for key in ports.keys() {
    names[key] = true
  }
  for key in graph.constants.keys() {
    names[key] = true
  }
  let nodes = Map([])
  for node in self.info.nodes {
    nodes[node.name] = true
  }
  let raw = self.graph.all(1)
  let weights = self.graph.all(5)
  let values = self.graph.all(13)
  let types = self.declared_types()
  let rename = Map([])
  // Emit bounds immediately after the producer. Every consumer, including
  // implicit reads inside subgraphs, still refers to the original name.
  let changed = []
  for index in order {
    let node = self.info.nodes[index]
    let pos = changed.length()
    changed.push(raw[index])
    for name in node.outputs {
      guard limits.get(name) is Some(limit) else { continue }
      guard ports.get(name) is Some(port) && port.dtype != "undefined" else {
        raise @mtc.InvalidInput(
          "\{name}: missing tensor type, run shape inference before setting upper bounds",
        )
      }
      let copy = fresh_name(names, name + "_copy")
      let cap = fresh_name(names, name + "_upper_bound")
      let key = fresh_name(nodes, name + "_min")
      rename[name] = copy
      weights.push(bound_initializer(cap, port, limit, opset))
      if types.get(name) is Some(original) {
        values.push(
          original.message().replacing(1, [string_value(copy)]).nested(),
        )
      }
      changed.push(make_node("Min", [copy, cap], [name], key, "", {}))
    }
    if changed.length() > pos + 1 {
      changed[pos] = renamed_node(raw[index], 2, rename)
    }
  }
  let updated = self.graph
    .replacing(1, changed)
    .replacing(5, weights)
    .replacing(13, values)
  self.edit_graph(updated)
}

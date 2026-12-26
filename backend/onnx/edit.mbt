// SPDX-License-Identifier: Apache-2.0

///|
// Replace all occurrences of a tag while retaining unrelated data, including
// unknown protobuf fields. Never mutate an existing model.
fn Message::replacing(
  self : Message,
  tag : Int32,
  values : ArrayView[Value],
) -> Message {
  let result = []
  let mut inserted = false
  for field in self.fields {
    if field.tag != tag {
      result.push(field)
    } else if !inserted {
      for value in values {
        result.push({ tag, value, })
      }
      inserted = true
    }
  }
  if !inserted {
    for value in values {
      result.push({ tag, value, })
    }
  }
  { fields: result, }
}

///|
fn Message::nested(self : Message) -> Value {
  Nested(self, self.encoded_size())
}

///|
fn string_value(s : String) -> Value {
  Blob(@utf8.encode(s)[:])
}

///|
fn port_value(port : @mtc.TensorSpec) -> Value raise @mtc.InputError {
  guard @mtc.DataType::parse(port.dtype) is Some(dtype) else {
    raise @mtc.InvalidInput("unsupported ONNX port type: \{port.dtype}")
  }
  typed_port_value(port, dtype.onnx())
}

///|
fn typed_port_value(
  port : @mtc.TensorSpec,
  code : Int32,
) -> Value raise @mtc.InputError {
  let shape : Message = { fields: [], }
  for dim in port.shape {
    let item : Message = { fields: [], }
    match dim {
      Fixed(x) if x >= 0 =>
        item.fields.push({ tag: 1, value: Number(x.to_uint64()), })
      Symbol(s) if !s.is_blank() =>
        item.fields.push({ tag: 2, value: string_value(s), })
      Dynamic => ()
      _ => raise @mtc.InvalidInput("invalid ONNX dimension in \{port.name}")
    }
    shape.fields.push({ tag: 1, value: item.nested(), })
  }
  let tensor : Message = {
    fields: [
      { tag: 1, value: Number(code.to_uint64()), },
      { tag: 2, value: shape.nested(), },
    ],
  }
  let kind : Message = { fields: [{ tag: 1, value: tensor.nested(), }], }
  let info : Message = {
    fields: [
      { tag: 1, value: string_value(port.name), },
      { tag: 2, value: kind.nested(), },
    ],
  }
  info.nested()
}

///|
fn Model::edit_graph(
  self : Model,
  graph : Message,
) -> Model raise @mtc.InputError {
  assemble(self.header, graph)
}

///|
fn Model::declared_types(
  self : Model,
) -> Map[String, Value] raise @mtc.InputError {
  let entries = Map([])
  for tag in [13, 11, 12] {
    for data in self.graph.all(tag) {
      let info = data.message()
      if info.one(2) is Some(_) {
        entries[info.text(1)] = data
      }
    }
  }
  entries
}

///|
fn Model::types(self : Model) -> Map[String, Value] raise @mtc.InputError {
  let entries = self.declared_types()
  for t in self.info.initializers {
    if !entries.contains(t.name) && @mtc.DataType::parse(t.dtype) is Some(_) {
      let shape : ReadOnlyArray[@mtc.Dimension] = t.shape.map(d => Fixed(d))
      entries[t.name] = port_value(@mtc.spec(t.name, t.dtype, shape[:]))
    }
  }
  entries
}

///|
/// Return the nonempty output names of all top-level nodes in graph order.
pub fn Model::layer_outputs(self : Model) -> Array[String] {
  let names = []
  for n in self.info.nodes {
    for name in n.outputs {
      if !name.is_empty() {
        names.push(name)
      }
    }
  }
  names
}

///|
fn Model::names(self : Model) -> Map[String, Bool] {
  let names = Map([])
  for port in self.info.inputs {
    names[port.name] = true
  }
  for t in self.info.initializers {
    names[t.name] = true
  }
  for name in self.layer_outputs() {
    names[name] = true
  }
  names
}

///|
fn ensure_known(
  names : ArrayView[String],
  symbols : Map[String, Bool],
) -> Unit raise @mtc.InputError {
  let seen = Map([])
  for name in names {
    guard !name.is_empty() && symbols.contains(name) else {
      raise @mtc.InvalidInput("unknown tensor: \{name}")
    }
    guard !seen.contains(name) else {
      raise @mtc.InvalidInput("duplicate tensor: \{name}")
    }
    seen[name] = true
  }
}

///|
fn updated_port(
  original : Value?,
  spec : @mtc.TensorSpec,
) -> Value raise @mtc.InputError {
  let value = port_value(spec)
  if original is Some(old) {
    let changed = value.message()
    return old.message().replacing(2, changed.all(2)).nested()
  }
  value
}

///|
/// Update declared types and shapes. Unlisted ports, docstrings, metadata
/// and unrelated value declarations are retained. New internal tensor
/// descriptions become value_info entries.
pub fn Model::annotate(
  self : Model,
  specs : ArrayView[@mtc.TensorSpec],
) -> Model raise @mtc.InputError {
  let overrides = Map([])
  let names = self.names()
  for spec in specs {
    guard names.contains(spec.name) && !overrides.contains(spec.name) else {
      raise @mtc.InvalidInput("unknown or duplicate annotation: \{spec.name}")
    }
    overrides[spec.name] = spec
  }
  let applied = Map([])
  let mut graph = self.graph
  for tag in [11, 12, 13] {
    let ports = []
    for value in self.graph.all(tag) {
      let name = value.message().text(1)
      if overrides.get(name) is Some(spec) {
        ports.push(updated_port(Some(value), spec))
        applied[name] = true
      } else {
        ports.push(value)
      }
    }
    if tag == 13 {
      for spec in specs {
        if !applied.contains(spec.name) {
          ports.push(port_value(spec))
        }
      }
    }
    graph = graph.replacing(tag, ports)
  }
  self.edit_graph(graph)
}

///|
fn select_ports(
  names : ArrayView[String],
  entries : Map[String, Value],
  allow_untyped~ : Bool = false,
) -> Array[Value] raise @mtc.InputError {
  let ports = []
  for name in names {
    if entries.get(name) is Some(value) {
      ports.push(value)
    } else if allow_untyped {
      let port : Message = { fields: [{ tag: 1, value: string_value(name), }], }
      ports.push(port.nested())
    } else {
      raise @mtc.InvalidInput(
        "\{name}: missing type or shape, infer shapes or provide an annotation",
      )
    }
  }
  ports
}

///|
/// Mark existing tensors as graph outputs in the requested order. Pass
/// allow_untyped only for an intermediate graph used by a shape inference
/// backend. Output selection alone does not prune producers.
pub fn Model::mark_outputs(
  self : Model,
  names : ArrayView[String],
  allow_untyped~ : Bool = false,
) -> Model raise @mtc.InputError {
  guard !names.is_empty() else {
    raise @mtc.InvalidInput("no graph outputs selected")
  }
  ensure_known(names, self.names())
  let types = self.types()
  let outputs = select_ports(names, types, allow_untyped~)
  let taken = Map([])
  for name in names {
    taken[name] = true
  }
  for input in self.info.inputs {
    taken[input.name] = true
  }
  let values = []
  for tag in [13, 12] {
    for value in self.graph.all(tag) {
      let name = value.message().text(1)
      if !taken.contains(name) {
        values.push(value)
        taken[name] = true
      }
    }
  }
  self.edit_graph(self.graph.replacing(12, outputs).replacing(13, values))
}

///|
/// Forget stale top-level output and intermediate shapes before inference.
/// Also forget derived tensor element types at and downstream of changed_types.
/// Input contracts, initializer aliases and port metadata stay intact.
pub fn Model::clear_inferred_shapes(
  self : Model,
  changed_types~ : ArrayView[String] = [],
) -> Model raise @mtc.InputError {
  let inputs = self.constant_names()
  for port in self.info.inputs {
    inputs[port.name] = true
  }
  let changed = Map([])
  if !changed_types.is_empty() {
    let deps = self.dependencies()
    ensure_known(changed_types, self.names())
    for name in changed_types {
      changed[name] = true
    }
    for i in self.topological_order(deps) {
      if deps.reads[i].any(name => changed.contains(name)) {
        for name in self.info.nodes[i].outputs {
          if !name.is_empty() {
            changed[name] = true
          }
        }
      }
    }
  }
  let mut graph = self.graph
  for tag in [12, 13] {
    let entries = []
    for item in graph.all(tag) {
      let port = item.message()
      let name = port.text(1)
      if !inputs.contains(name) &&
        port.sub(2) is Some(kind) &&
        kind.sub(1) is Some(tensor) &&
        (changed.contains(name) || tensor.one(2) is Some(_)) {
        // Keep the TypeProto shell. ONNX can append a duplicate value_info
        // when the entire type field is absent.
        let mut unshaped = tensor.replacing(2, [])
        if changed.contains(name) {
          unshaped = unshaped.replacing(1, [])
        }
        let updated = kind.replacing(1, [unshaped.nested()])
        entries.push(port.replacing(2, [updated.nested()]).nested())
      } else {
        entries.push(item)
      }
    }
    graph = graph.replacing(tag, entries)
  }
  self.edit_graph(graph)
}

///|
/// Build a temporary inference graph with untyped outputs for selected
/// tensors, defaulting to the output of every top-level layer.
/// Discard old output and intermediate declarations only in this probe,
/// so a change to an input shape can propagate even across fixed axes.
pub fn Model::shape_probe(
  self : Model,
  outputs? : Array[String],
) -> Model raise @mtc.InputError {
  let names = outputs.unwrap_or_else(() => self.layer_outputs())
  guard !names.is_empty() else {
    raise @mtc.InvalidInput("no shape probe outputs selected")
  }
  ensure_known(names, self.names())
  let ports = select_ports(names, Map([]), allow_untyped=true)
  self.edit_graph(self.graph.replacing(12, ports).replacing(13, []))
}

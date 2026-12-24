// SPDX-License-Identifier: Apache-2.0
//
// Keep model I/O in its declared type, as with Polygraphy ConvertToFp16.
// Assign a type to each producer and share one cast per precision boundary.

///|
fn supports_half(n : Node) -> Bool {
  if !n.domain.is_empty() {
    return false
  }
  match n.op {
    "Abs"
    | "Acos"
    | "Acosh"
    | "Add"
    | "ArgMax"
    | "ArgMin"
    | "Asin"
    | "Asinh"
    | "Atan"
    | "Atanh"
    | "AveragePool"
    | "Ceil"
    | "Clip"
    | "Concat"
    | "Conv"
    | "ConvTranspose"
    | "Cos"
    | "Cosh"
    | "DepthToSpace"
    | "Div"
    | "Elu"
    | "Equal"
    | "Erf"
    | "Exp"
    | "Expand"
    | "Flatten"
    | "Floor"
    | "Gather"
    | "GatherElements"
    | "GatherND"
    | "Gelu"
    | "Gemm"
    | "GlobalAveragePool"
    | "GlobalMaxPool"
    | "Greater"
    | "GreaterOrEqual"
    | "HardSigmoid"
    | "HardSwish"
    | "Identity"
    | "IsInf"
    | "IsNaN"
    | "LeakyRelu"
    | "Less"
    | "LessOrEqual"
    | "Log"
    | "LogSoftmax"
    | "MatMul"
    | "MaxPool"
    | "Mean"
    | "Mul"
    | "Neg"
    | "Pad"
    | "Pow"
    | "PRelu"
    | "Reciprocal"
    | "ReduceL1"
    | "ReduceL2"
    | "ReduceLogSum"
    | "ReduceLogSumExp"
    | "ReduceMax"
    | "ReduceMean"
    | "ReduceMin"
    | "ReduceProd"
    | "ReduceSum"
    | "ReduceSumSquare"
    | "Relu"
    | "Reshape"
    | "Round"
    | "Selu"
    | "Sigmoid"
    | "Sign"
    | "Sin"
    | "Sinh"
    | "Slice"
    | "Softmax"
    | "Softplus"
    | "Softsign"
    | "SpaceToDepth"
    | "Split"
    | "Sqrt"
    | "Squeeze"
    | "Sub"
    | "Sum"
    | "Tan"
    | "Tanh"
    | "Tile"
    | "Transpose"
    | "Unsqueeze"
    | "Where" => true
    "Constant" => n.attributes.any(a => a.name == "value" && a.kind == "tensor")
    _ => false
  }
}

///|
fn half_data(tensor : Message, info : Weight) -> Value raise @mtc.InputError {
  // Constant attributes may have anonymous TensorProto values.
  let descriptor = if info.name.is_empty() {
    { ..info, name: "Constant", }
  } else {
    info
  }
  let bytes = tensor.payload(descriptor)
  let out = @buffer.Buffer(capacity=bytes.length() / 2)
  for i = 0; i < bytes.length(); i = i + 4 {
    guard bytes[i:] is [u32le(bits), ..] else {
      raise @mtc.InvalidInput("truncated float32 initializer")
    }
    let x = Float::reinterpret_from_uint(bits).to_double()
    // Match the finite clipping bounds of the upstream conversion path.
    let clipped = if x == 0.0 || !x.is_finite() {
      x
    } else if x < 0.0 {
      -(-x).clamp(min=1.0e-7, max=1.0e4)
    } else {
      x.clamp(min=1.0e-7, max=1.0e4)
    }
    out.write_uint16_le(@datatype.encode_float16(clipped))
  }
  tensor.replacing(2, [Number(10UL)]).with_data(out.to_bytes())
}

///|
fn half_constant(data : Value) -> Value raise @mtc.InputError {
  let node = data.message()
  let attrs = node.all(5)
  for i, attr in attrs {
    let a = attr.message()
    if a.text(1) == "value" &&
      a.sub(5) is Some(tensor) &&
      tensor.number(2) == 1L {
      attrs[i] = a
        .replacing(5, [half_data(tensor, weight_info(tensor))])
        .nested()
    }
  }
  node.replacing(5, attrs).nested()
}

///|
fn half_port(port : Value, name : String) -> Value raise @mtc.InputError {
  let old = port.message()
  guard old.sub(2) is Some(kind) && kind.sub(1) is Some(tensor) else {
    raise @mtc.InvalidInput("expected dense floating tensor: \{name}")
  }
  let half = tensor.replacing(1, [Number(10UL)]).nested()
  old
  .replacing(1, [string_value(name)])
  .replacing(2, [kind.replacing(1, [half]).nested()])
  .nested()
}

///|
priv struct PrecisionPlan {
  // Floating point names which need a half-precision definition and/or
  // a full-precision definition, indexed by the original tensor name.
  half : Map[String, Bool]
  full : Map[String, Bool]
  produces_half : Map[String, Bool]
  floats : Map[String, Value]
}

///|
fn Model::precision_plan(
  self : Model,
  names : Map[String, Bool],
) -> PrecisionPlan raise @mtc.InputError {
  let types = self.types()
  let floats = Map([])
  for key, port in types {
    let dtype = tensor_info(port.message()).dtype
    guard dtype != "float16" else {
      raise @mtc.InvalidInput("graph already contains float16 tensor: \{key}")
    }
    if dtype == "float32" {
      floats[key] = port
    }
  }
  let deps = self.dependencies(reserved=names)
  let half = Map([])
  let full = Map([])
  let produces_half = Map([])
  for output in self.info.outputs {
    full[output.name] = true
  }
  for input in self.info.inputs {
    full[input.name] = true
  }
  for n in self.info.nodes {
    let eligible = supports_half(n)
    for name in deps.reads[n.index] {
      if !floats.contains(name) {
        continue
      }
      if eligible {
        half[name] = true
      } else {
        full[name] = true
      }
    }
    for output in n.outputs {
      if output.is_empty() {
        continue
      }
      guard types.contains(output) else {
        raise @mtc.InvalidInput(
          "missing metadata for \{output}, infer shapes before fp16 conversion",
        )
      }
      if eligible && floats.contains(output) {
        produces_half[output] = true
        half[output] = true
      }
    }
  }
  for w in self.info.initializers {
    if half.contains(w.name) && !full.contains(w.name) {
      produces_half[w.name] = true
    }
  }
  { half, full, produces_half, floats, }
}

///|
/// Lower supported FP32 operators and their weights to float16. Keep the
/// public model I/O, unsupported operators and nested subgraphs in their
/// existing types. Requires known element types for all layer outputs.
pub fn Model::to_fp16(self : Model) -> Model raise @mtc.InputError {
  guard self.info.opsets.any(op => op.domain.is_empty() && op.version >= 9) else {
    raise @mtc.InvalidInput("float16 conversion requires ONNX opset 9 or newer")
  }
  let names = self.names()
  let plan = self.precision_plan(names)
  if plan.half.is_empty() {
    return self
  }
  for node in self.info.nodes {
    names[node.name] = true
  }
  let aliases = Map([])
  let nodes = self.graph.all(1)
  let values = self.graph.all(13)
  for i, v in values {
    let key = v.message().text(1)
    if plan.produces_half.contains(key) && !plan.full.contains(key) {
      values[i] = half_port(v, key)
    }
  }
  for key, _ in plan.half {
    let from_half = plan.produces_half.contains(key)
    if from_half && !plan.full.contains(key) {
      continue
    }
    let name = fresh_name(names, key + "__fp16")
    aliases[key] = name
    let (src, dest, to) = if from_half {
      (name, key, 1L)
    } else {
      (key, name, 10L)
    }
    let label = fresh_name(names, key + "__cast")
    nodes.push(
      make_node("Cast", [src], [dest], label, "", { "to": Integer(to) }),
    )
    values.push(half_port(plan.floats[key], name))
  }
  for n in self.info.nodes {
    if !supports_half(n) {
      continue
    }
    let mut wire = nodes[n.index]
    if n.op == "Constant" {
      wire = half_constant(wire)
    }
    if n.inputs.any(k => aliases.contains(k)) {
      wire = renamed_node(wire, 1, aliases)
    }
    if n.outputs.any(k => aliases.contains(k)) {
      wire = renamed_node(wire, 2, aliases)
    }
    nodes[n.index] = wire
  }
  let weights = self.graph.all(5)
  for i, w in self.info.initializers {
    if plan.produces_half.contains(w.name) {
      weights[i] = half_data(weights[i].message(), w)
    }
  }
  self
  .edit_graph(
    self.graph.replacing(1, nodes).replacing(5, weights).replacing(13, values),
  )
  .toposort()
}

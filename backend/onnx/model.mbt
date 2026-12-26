// SPDX-License-Identifier: Apache-2.0
//
// ONNX field numbers follow onnx/onnx.proto. Keep the original protobuf
// messages separate from the immutable, human-readable graph summary.

///|
/// Graph value metadata. An absent shape indicates unknown rank. An empty
/// shape represents a scalar. Dynamic and symbolic axes remain distinct.
#derive(ToJson)
pub struct TensorInfo {
  name : String
  dtype : String
  shape : ReadOnlyArray[@mtc.Dimension]?
}

///|
/// A dense initializer. External file references are reported as metadata.
/// Parsing a model never opens a path supplied by the graph.
#derive(ToJson)
pub struct Weight {
  name : String
  dtype : String
  shape : ReadOnlyArray[Int32]
  external_data : String?
}

///|
/// ONNX attribute name, type and a compact value. Tensor-valued attributes
/// include their metadata. Subgraphs include their name and node count.
#derive(ToJson)
pub struct Attribute {
  name : String
  kind : String
  value : Json
}

///|
/// One operation, in graph order. Empty strings denote omitted optional ports.
#derive(ToJson)
pub struct Node {
  index : Int32
  name : String
  domain : String
  op : String
  inputs : ReadOnlyArray[String]
  outputs : ReadOnlyArray[String]
  attributes : ReadOnlyArray[Attribute]
}

///|
/// Imported operator set and version.
#derive(ToJson)
pub struct Opset {
  domain : String
  version : Int32
}

///|
/// Summary of the top-level graph. Fields not displayed in the summary
/// remain in the serialized model.
#derive(ToJson)
pub struct GraphInfo {
  name : String
  ir_version : Int32
  producer : String
  producer_version : String
  opsets : ReadOnlyArray[Opset]
  inputs : ReadOnlyArray[TensorInfo]
  outputs : ReadOnlyArray[TensorInfo]
  values : ReadOnlyArray[TensorInfo]
  initializers : ReadOnlyArray[Weight]
  nodes : ReadOnlyArray[Node]
  sparse_initializers : Int32
  functions : Int32
}

///|
/// A decoded model with immutable source buffers and a top-level graph.
struct Model {
  header : Message
  graph : Message
  original : BytesView?
  info : GraphInfo
}

///|
/// Inspect graph structure without a runtime session or external weights.
pub fn Model::info(self : Model) -> GraphInfo {
  self.info
}

///|
/// Export an ONNX ModelProto, retaining unknown fields and their order.
pub fn Model::serialize(self : Model) -> Bytes {
  match self.original {
    Some(bytes) => bytes.to_owned()
    None => self.header.encode_model(self.graph)
  }
}

///|
fn element_name(code : Int32) -> String {
  if @mtc.DataType::from_onnx(code) is Some(dtype) {
    return dtype.name()
  }
  match code {
    0 => "undefined"
    8 => "string"
    14 => "complex64"
    15 => "complex128"
    17 => "float8e4m3fn"
    18 => "float8e4m3fnuz"
    19 => "float8e5m2"
    20 => "float8e5m2fnuz"
    21 => "uint4"
    22 => "int4"
    23 => "float4e2m1"
    24 => "float8e8m0"
    25 => "uint2"
    26 => "int2"
    _ => "type-\{code}"
  }
}

///|
fn Message::sub(self : Message, tag : Int32) -> Message? raise @mtc.InputError {
  if self.one(tag) is Some(v) {
    Some(v.message())
  } else {
    None
  }
}

///|
fn dimension(d : Message) -> @mtc.Dimension raise @mtc.InputError {
  let label = d.text(2)
  if d.one(1) is Some(_) {
    guard label.is_empty() else {
      raise @mtc.InvalidInput("ONNX: dimension has both a value and a symbol")
    }
    Fixed(extent(d.number(1)))
  } else if label.is_empty() {
    Dynamic
  } else {
    Symbol(label)
  }
}

///|
fn tensor_info(port : Message) -> TensorInfo raise @mtc.InputError {
  let name = port.text(1)
  guard port.sub(2) is Some(t) else {
    return { name, dtype: "undefined", shape: None, }
  }
  guard t.sub(1) is Some(tensor) else {
    let dtype = if t.one(4) is Some(_) {
      "sequence"
    } else if t.one(5) is Some(_) {
      "map"
    } else if t.one(8) is Some(_) {
      "sparse_tensor"
    } else if t.one(9) is Some(_) {
      "optional"
    } else {
      "unknown"
    }
    return { name, dtype, shape: None, }
  }
  let dtype = element_name(extent(tensor.number(1)))
  let shape = if tensor.sub(2) is Some(dims) {
    Some(ReadOnlyArray::from_array(dims.messages(1).map(dimension)))
  } else {
    None
  }
  { name, dtype, shape, }
}

///|
fn weight_info(t : Message) -> Weight raise @mtc.InputError {
  let name = t.text(8)
  let dtype = element_name(extent(t.number(2)))
  let shape = ReadOnlyArray::from_array(t.integers(1).map(extent))
  let mut external_data = None
  for pair in t.messages(13) {
    if pair.text(1) == "location" {
      external_data = Some(pair.text(2))
    }
  }
  { name, dtype, shape, external_data, }
}

///|
fn node_info(index : Int32, node : Message) -> Node raise @mtc.InputError {
  let inputs = ReadOnlyArray::from_array(node.all(1).map(v => v.text()))
  let outputs = ReadOnlyArray::from_array(node.all(2).map(v => v.text()))
  {
    index,
    name: node.text(3),
    domain: node.text(7),
    op: node.text(4),
    inputs,
    outputs,
    attributes: ReadOnlyArray::from_array(node.messages(5).map(attribute_info)),
  }
}

///|
/// Decode a binary ONNX ModelProto. Invalid protobuf, unrepresentable
/// dimensions and malformed strings raise an input error before execution.
pub fn parse(bytes : BytesView) -> Model raise @mtc.InputError {
  let header = decode(bytes)
  guard header.sub(7) is Some(graph) else {
    raise @mtc.InvalidInput("ONNX: missing model graph")
  }
  assemble(header, graph, original=bytes)
}

///|
// Edited graphs keep the original header until final serialization. This
// avoids copying a potentially large initializer set on each intermediate edit.
fn assemble(
  header : Message,
  graph : Message,
  original? : BytesView,
) -> Model raise @mtc.InputError {
  let opsets : Array[Opset] = header
    .messages(8)
    .map(o => { domain: o.text(1), version: extent(o.number(2)), })
  let info : GraphInfo = {
    name: graph.text(2),
    ir_version: extent(header.number(1)),
    producer: header.text(2),
    producer_version: header.text(3),
    opsets: ReadOnlyArray::from_array(opsets),
    inputs: ReadOnlyArray::from_array(graph.messages(11).map(tensor_info)),
    outputs: ReadOnlyArray::from_array(graph.messages(12).map(tensor_info)),
    values: ReadOnlyArray::from_array(graph.messages(13).map(tensor_info)),
    initializers: ReadOnlyArray::from_array(graph.messages(5).map(weight_info)),
    nodes: ReadOnlyArray::from_array(graph.messages(1).mapi(node_info)),
    sparse_initializers: graph.all(15).length(),
    functions: header.all(25).length(),
  }
  { header, graph, info, original, }
}

///|
/// Get dense model feeds suitable for the shared data generator. Initializers
/// listed as overridable inputs are excluded, as in a runtime session.
pub fn Model::input_metadata(
  self : Model,
) -> @mtc.TensorMetadata raise @mtc.InputError {
  let initializers = Map([])
  for item in self.info.initializers {
    initializers[item.name] = true
  }
  let specs = []
  for port in self.info.inputs {
    if initializers.contains(port.name) {
      continue
    }
    specs.push(port.spec("input"))
  }
  @mtc.metadata(specs)
}

///|
/// Get the declared dense outputs in graph order, preserving shared symbols.
/// Unknown ranks and unsupported element types have no dense contract.
pub fn Model::output_metadata(
  self : Model,
) -> @mtc.TensorMetadata raise @mtc.InputError {
  @mtc.metadata(self.info.outputs.map(port => port.spec("output"))[:])
}

///|
fn TensorInfo::spec(
  self : TensorInfo,
  kind : String,
) -> @mtc.TensorSpec raise @mtc.InputError {
  guard self.shape is Some(shape) else {
    raise @mtc.InvalidInput("\{self.name}: unknown \{kind} rank")
  }
  @mtc.spec(self.name, self.dtype, shape[:])
}

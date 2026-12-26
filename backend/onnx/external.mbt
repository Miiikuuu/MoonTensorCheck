// SPDX-License-Identifier: Apache-2.0
//
// Traverse tensor-bearing ONNX protobuf fields without interpreting arbitrary
// attributes as paths. File access is deliberately separate from the codec.

///|
/// An external binary tensor slice. Offsets are 64-bit file positions. Each
/// individual tensor must fit in a MoonBit byte buffer.
#derive(ToJson)
pub struct ExternalData {
  name : String
  location : String
  offset : Int64
  length : Int32
}

///|
/// A metadata-only reference. The byte range may exceed the size of an
/// in-memory buffer. Both file positions and lengths are checked Int64s.
#derive(ToJson)
pub struct ExternalRange {
  name : String
  location : String
  offset : Int64
  length : Int64
}

///|
/// A model plus the byte views to concatenate into its external data file.
pub struct ExternalModel {
  model : Model
  parts : ReadOnlyArray[BytesView]
}

///|
/// An external weight file, with its byte views in write order.
pub struct ExternalFile {
  location : String
  parts : ReadOnlyArray[BytesView]
}

///|
/// A serialized graph can refer to one shared file or a file per initializer.
/// Write each file relative to the model and keep its parts in order.
pub struct ExternalLayout {
  model : Model
  files : ReadOnlyArray[ExternalFile]
}

///|
priv enum Section {
  Header
  Graph
  Layer
  Attr
  FunctionBody
  Training
  Sparse
  Dense
}

///|
fn child_section(section : Section, tag : Int32) -> Section? {
  match (section, tag) {
    (Header, 7) | (Training, 1 | 2) | (Attr, 6 | 11) => Some(Graph)
    (Header, 20) => Some(Training)
    (Header, 25) => Some(FunctionBody)
    (Graph, 1) | (FunctionBody, 7) => Some(Layer)
    (Layer, 5) | (FunctionBody, 11) => Some(Attr)
    (Graph, 15) | (Attr, 22 | 23) => Some(Sparse)
    (Graph, 5) | (Attr, 5 | 10) | (Sparse, 1 | 2) => Some(Dense)
    _ => None
  }
}

///|
fn Message::rewrite_tensors(
  self : Message,
  section : Section,
  depth : Int32,
  apply : (Message) -> Value? raise @mtc.InputError,
) -> Message? raise @mtc.InputError {
  guard depth <= 256 else {
    raise @mtc.InvalidInput("ONNX tensor nesting exceeds the supported depth")
  }
  let mut changed = None
  for i, f in self.fields {
    guard child_section(section, f.tag) is Some(kind) else { continue }
    let child = f.value.message()
    let replacement = match kind {
      Dense => apply(child)
      _ => child.rewrite_tensors(kind, depth + 1, apply).map(m => m.nested())
    }
    if replacement is Some(value) {
      let fields = changed.unwrap_or_else(() => self.fields[:].to_owned())
      fields[i] = { tag: f.tag, value, }
      changed = Some(fields)
    }
  }
  changed.map(fields => { fields, })
}

///|
fn Model::rewrite_tensors(
  self : Model,
  apply : (Message) -> Value? raise @mtc.InputError,
) -> Model raise @mtc.InputError {
  let current = self.header.replacing(7, [self.graph.nested()])
  guard current.rewrite_tensors(Header, 0, apply) is Some(updated) else {
    return self
  }
  guard updated.sub(7) is Some(graph) else {
    raise @mtc.InvalidInput("missing graph")
  }
  assemble(updated, graph)
}

///|
fn check_location(path : String) -> Unit raise @mtc.InputError {
  guard !path.is_blank() && !path.contains_any(chars="\\:\u0000") else {
    raise @mtc.InvalidInput("invalid ONNX external data location")
  }
  for part in path.split("/") {
    guard !part.is_empty() && part != "." && part != ".." else {
      raise @mtc.InvalidInput(
        "external data location must be relative to the model directory",
      )
    }
  }
}

///|
fn decimal_field(text : String, key : String) -> Int64 raise @mtc.InputError {
  guard !text.is_empty() && text.iter().all(c => c >= '0' && c <= '9') else {
    raise @mtc.InvalidInput("invalid external data \{key}: \{text}")
  }
  @string.parse_int64(text) catch {
    _ => raise @mtc.InvalidInput("external data \{key} exceeds Int64")
  }
}

///|
fn Message::reference(self : Message) -> ExternalRange? raise @mtc.InputError {
  let kind = self.number(14)
  let entries = self.messages(13)
  if kind == 0L && entries.is_empty() {
    return None
  }
  let info = weight_info(self)
  guard kind == 1L &&
    !self.fields.any(f => f.tag is (3 | 4 | 5 | 6 | 7 | 9 | 10 | 11)) else {
    raise @mtc.InvalidInput(
      "\{info.name}: inconsistent external data declaration",
    )
  }
  let values = Map([])
  for entry in entries {
    let key = entry.text(1)
    guard !values.contains(key) else {
      raise @mtc.InvalidInput("duplicate external data key: \{key}")
    }
    values[key] = entry.text(2)
  }
  guard values.get("location") is Some(location) else {
    raise @mtc.InvalidInput("\{info.name}: missing external data location")
  }
  check_location(location)
  let length = info.storage_length()
  let offset = decimal_field(values.get("offset").unwrap_or("0"), "offset")
  if values.get("length") is Some(text) {
    guard decimal_field(text, "length") == length else {
      raise @mtc.InvalidInput(
        "\{info.name}: external length disagrees with shape and dtype",
      )
    }
  }
  guard offset <= 0x7fff_ffff_ffff_ffffL - length else {
    raise @mtc.InvalidInput("\{info.name}: external data range overflows")
  }
  Some({ name: info.name, location, offset, length, })
}

///|
/// Enumerate external ranges in protobuf traversal order, including nested
/// subgraphs, attributes and local functions. No payloads are opened or
/// allocated, even for individual tensors above the buffer size limit.
pub fn Model::external_ranges(
  self : Model,
) -> Array[ExternalRange] raise @mtc.InputError {
  let refs = []
  ignore(
    self.rewrite_tensors(tensor => {
      if tensor.reference() is Some(item) {
        refs.push(item)
      }
      None
    }),
  )
  refs
}

///|
/// Return references suitable for loading into individual MoonBit buffers.
/// Use external_ranges() when only inspecting the graph structure.
pub fn Model::external_data(
  self : Model,
) -> Array[ExternalData] raise @mtc.InputError {
  self
  .external_ranges()
  .map(item => {
    guard item.length <= @int.MAX_VALUE.to_int64() else {
      raise @mtc.InvalidInput(
        "\{item.name}: external initializer exceeds byte limit",
      )
    }
    ExternalData::{
      name: item.name,
      location: item.location,
      offset: item.offset,
      length: item.length.to_int(),
    }
  })
}

///|
/// Replace all external data references with checked raw payloads in the
/// same order as external_data(). Tensor names need not be globally unique.
pub fn Model::embed_external(
  self : Model,
  payloads : ArrayView[Bytes],
) -> Model raise @mtc.InputError {
  let mut index = 0
  let graph = self.rewrite_tensors(tensor => {
    guard tensor.reference() is Some(slice) else { return None }
    guard index < payloads.length() &&
      payloads[index].length().to_int64() == slice.length else {
      raise @mtc.InvalidInput(
        "\{slice.name}: missing or truncated external data",
      )
    }
    let payload = payloads[index]
    index += 1
    Some(tensor.with_data(payload))
  })
  guard index == payloads.length() else {
    raise @mtc.InvalidInput("unexpected external payloads")
  }
  graph
}

///|
fn data_pair(key : String, value : String) -> Value {
  let pair : Message = {
    fields: [
      { tag: 1, value: string_value(key), },
      { tag: 2, value: string_value(value), },
    ],
  }
  pair.nested()
}

///|
// The ONNX shape inferencer may require initializer values before a
// runtime can materialize external buffers. Preserve these dependencies,
// including constant expressions producing a shape, axes or a split size.
fn Model::shape_operands(
  self : Model,
) -> Map[String, Bool] raise @mtc.InputError {
  let deps = self.dependencies()
  let protected_names = Map([])
  let todo = []
  for layer in self.info.nodes {
    if !layer.domain.is_empty() {
      continue
    }
    for i, key in layer.inputs {
      let required = match layer.op {
        "ConstantOfShape" | "Range" => true
        "Resize" | "Slice" | "Upsample" => i > 0
        "Expand"
        | "Reshape"
        | "Split"
        | "Squeeze"
        | "Unsqueeze"
        | "Tile"
        | "TopK"
        | "OneHot"
        | "Trilu"
        | "DFT" => i == 1
        "Pad" => i == 1 || i == 3
        s if s.has_prefix("Reduce") => i == 1
        _ => false
      }
      if required && !key.is_empty() {
        todo.push(key)
      }
    }
  }
  while todo.pop() is Some(key) {
    if protected_names.contains(key) {
      continue
    }
    protected_names[key] = true
    if deps.producer.get(key) is Some(i) {
      let n = self.info.nodes[i]
      if n.op != "Shape" && n.op != "Size" {
        todo.append(deps.reads[i])
      }
    }
  }
  protected_names
}

///|
/// Move dense top-level initializers at or above a byte threshold to a
/// single relative file. Shape operands remain inline for shape inference.
/// The caller writes parts in order without padding.
/// An empty parts array means no file is needed.
pub fn Model::externalize(
  self : Model,
  location : String,
  size_threshold~ : Int32 = 1024,
) -> ExternalModel raise @mtc.InputError {
  let layout = self.external_layout(location, size_threshold~)
  let parts : ReadOnlyArray[BytesView] = if layout.files.is_empty() {
    []
  } else {
    layout.files[0].parts
  }
  { model: layout.model, parts, }
}

///|
/// Plan a shared external file, or set all_tensors_to_one_file=false
/// for separate files named location.0, location.1 and so on. Filenames
/// never depend on tensor names. Shape controls stay embedded. This
/// operation returns views of the weight payloads and performs no I/O.
pub fn Model::external_layout(
  self : Model,
  location : String,
  size_threshold~ : Int32 = 1024,
  all_tensors_to_one_file~ : Bool = true,
) -> ExternalLayout raise @mtc.InputError {
  check_location(location)
  guard size_threshold >= 0 && self.external_ranges().is_empty() else {
    raise @mtc.InvalidInput(
      "externalization needs embedded weights and a nonnegative threshold",
    )
  }
  let mut offset = 0L
  let parts = []
  let files : Array[ExternalFile] = []
  let raw = self.graph.all(5)
  let inline = self.shape_operands()
  for i, info in self.info.initializers {
    if inline.contains(info.name) || storage_bits(info.dtype) is None {
      continue
    }
    let proto = raw[i].message()
    let data = proto.packed_payload(info)
    if data.is_empty() || data.length() < size_threshold {
      continue
    }
    let name = if all_tensors_to_one_file {
      location
    } else {
      "\{location}.\{files.length()}"
    }
    let references = [
      data_pair("location", name),
      data_pair("offset", offset.to_string()),
      data_pair("length", data.length().to_string()),
    ]
    raw[i] = proto
      .without_data()
      .replacing(13, references)
      .replacing(14, [Number(1UL)])
      .nested()
    if all_tensors_to_one_file {
      parts.push(data)
      offset += data.length().to_int64()
    } else {
      files.push({ location: name, parts: [data], })
    }
  }
  if !parts.is_empty() {
    files.push({ location, parts: ReadOnlyArray::from_array(parts), })
  }
  let model = if files.is_empty() {
    self
  } else {
    self.edit_graph(self.graph.replacing(5, raw))
  }
  { model, files: ReadOnlyArray::from_array(files), }
}

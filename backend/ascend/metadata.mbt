// SPDX-License-Identifier: Apache-2.0

///|
/// A dense OM tensor. For dynamic batches, input axis zero is -1. Output
/// shapes and byte sizes describe capacity. Each inference returns only the
/// actual output shape and bytes. raw_name retains the AscendCL spelling.
#derive(ToJson)
pub struct Binding {
  name : String
  raw_name : String
  dtype : String
  shape : ReadOnlyArray[Int32]
  format : String
  bytes : Int32
}

///|
/// Input and output bindings and supported batch sizes (empty for static OM).
#derive(ToJson)
pub struct ModelInfo {
  inputs : ReadOnlyArray[Binding]
  outputs : ReadOnlyArray[Binding]
  batches : ReadOnlyArray[Int32]
}

///|
fn Binding::batched(self : Binding) -> Bool {
  !self.shape.is_empty() && self.shape[0] == -1
}

///|
// A continuous metadata bound alone would incorrectly accept batch 3 for
// an OM compiled with discrete sizes 1, 2 and 4.
fn ModelInfo::batch(
  self : ModelInfo,
  extent : (Int32) -> Int32,
) -> Int32 raise @mtc.InputError {
  if self.batches.is_empty() {
    return 0
  }
  for i, port in self.inputs {
    if port.batched() {
      let n = extent(i)
      guard self.batches.contains(n) else {
        raise @mtc.InvalidInput(
          "unsupported OM batch size \{n}, expected one of \{@json.to_json(self.batches).stringify()}",
        )
      }
      return n
    }
  }
  raise @mtc.InvalidInput("OM batch control without a dynamic input")
}

///|
/// The same input contract used for validation and data generation.
pub fn ModelInfo::input_metadata(
  self : ModelInfo,
) -> @mtc.TensorMetadata raise @mtc.InputError {
  let specs = self.inputs.map(port => {
    let dims : ReadOnlyArray[@mtc.Dimension] = port.shape.map(n => {
      if n == -1 {
        Symbol("batch")
      } else {
        Fixed(n)
      }
    })
    if port.batched() {
      let lo = self.batches[0]
      let hi = self.batches[self.batches.length() - 1]
      @mtc.spec(
        port.name,
        port.dtype,
        dims[:],
        min_shape=port.shape.map(n => if n == -1 { lo } else { n }),
        max_shape=port.shape.map(n => if n == -1 { hi } else { n }),
      )
    } else {
      @mtc.spec(port.name, port.dtype, dims[:])
    }
  })
  @mtc.metadata(specs[:])
}

///|
fn output_name(raw : String) -> String {
  // ATC often encodes ONNX outputs as "node:slot:tensor". Preserve
  // embedded colons in tensor names and do not drop a plain ":0" suffix.
  guard raw.split_once(":") is Some((node, rest)) &&
    !node.is_empty() &&
    rest.split_once(":") is Some((slot, tensor)) &&
    !slot.is_empty() &&
    slot.iter().all(c => c is ('0'..<='9')) &&
    !tensor.is_empty() else {
    return raw
  }
  tensor.to_owned()
}

///|
fn element_type(code : Int32) -> @mtc.DataType raise @mtc.InputError {
  match code {
    0 => F32
    1 => F16
    2 => I8
    3 => I32
    4 => U8
    6 => I16
    7 => U16
    8 => U32
    9 => I64
    10 => U64
    11 => F64
    12 => Boolean
    27 => BF16
    _ => raise @mtc.InvalidInput("unsupported AscendCL data type \{code}")
  }
}

///|
fn binding(
  raw_name : String,
  info : FixedArray[Int32],
  normalize~ : Bool,
  max_batch~ : Int32 = 0,
) -> Binding raise @mtc.InputError {
  guard info.length() >= 3 && !raw_name.is_blank() else {
    raise @mtc.InvalidInput("invalid OM tensor metadata")
  }
  guard !(raw_name is ("ascend_mbatch_shape_data" | "ascend_dynamic_aipp_data")) else {
    raise @mtc.InvalidInput(
      "dynamic OM control input \{raw_name} is unsupported",
    )
  }
  let name = if normalize { output_name(raw_name) } else { raw_name }
  let dtype = element_type(info[0])
  let format = match info[1] {
    0 => "NCHW"
    1 => "NHWC"
    2 => "ND"
    27 => "NDHWC"
    30 => "NCDHW"
    code =>
      raise @mtc.InvalidInput("\{name}: unsupported OM storage format \{code}")
  }
  let bytes = info[2]
  let mut size = dtype.itemsize()
  let shape = ReadOnlyArray::makei(info.length() - 3, i => {
    let declared = info[i + 3]
    let dim = if i == 0 && declared == -1 { max_batch } else { declared }
    guard dim > 0 && size <= 0x7fffffff / dim else {
      raise @mtc.InvalidInput(
        "\{name}: expected a positive static OM shape within 2 GiB",
      )
    }
    size = size * dim
    declared
  })
  guard size == bytes else {
    raise @mtc.InvalidInput(
      "\{name}: expected \{size} dense bytes, AscendCL reports \{bytes}",
    )
  }
  { name, raw_name, dtype: dtype.name(), shape, format, bytes, }
}

///|
fn Handle::bindings(
  self : Handle,
  kind : Int32,
  normalize~ : Bool,
  max_batch~ : Int32 = 0,
) -> ReadOnlyArray[Binding] raise @mtc.InputError {
  let names = Map([])
  ReadOnlyArray::makei(self.count(kind), i => {
    let bytes = self.name(kind, i)
    self.check()
    let raw = @utf8.decode(bytes, ignore_bom=false) catch {
      _ => raise @mtc.InvalidInput("OM tensor name is not UTF-8")
    }
    let info = self.spec(kind, i)
    self.check()
    let item = binding(raw, info, normalize~, max_batch~)
    guard !item.name.is_blank() && !names.contains(item.name) else {
      let hint = if normalize { ", try --ascend-raw-names" } else { "" }
      raise @mtc.InvalidInput(
        "blank or duplicate OM tensor name: \{item.name}\{hint}",
      )
    }
    names[item.name] = true
    item
  })
}

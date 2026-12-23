// SPDX-License-Identifier: Apache-2.0

///|
fn float_values(
  attr : Message,
  tag : Int32,
) -> Array[Double] raise @mtc.InputError {
  let result = []
  for value in attr.all(tag) {
    let data = match value {
      Bits32(bits) | Blob(bits) => bits
      _ => raise @mtc.InvalidInput("ONNX: expected float32 attribute")
    }
    for i = 0; i < data.length(); i = i + 4 {
      guard data[i:] is [u32le(n), ..] else {
        raise @mtc.InvalidInput("ONNX: truncated float32 attribute")
      }
      result.push(Float::reinterpret_from_uint(n).to_double())
    }
  }
  result
}

///|
fn text_value(value : Value) -> Json raise @mtc.InputError {
  let data = value.blob()
  let text = @utf8.decode(data, ignore_bom=false) catch {
    _ => return { "bytes": @json.to_json(data.length()) }
  }
  @json.to_json(text)
}

///|
fn attribute_info(attr : Message) -> Attribute raise @mtc.InputError {
  let name = attr.text(1)
  let (kind, value) : (String, Json) = match extent(attr.number(20)) {
    1 => {
      guard float_values(attr, 2) is [x] else {
        raise @mtc.InvalidInput("ONNX: expected scalar float attribute \{name}")
      }
      ("float", @json.to_json(x))
    }
    2 => ("int", json_integer(attr.number(3)))
    3 => {
      let text = if attr.one(4) is Some(v) {
        text_value(v)
      } else {
        @json.to_json("")
      }
      ("string", text)
    }
    4 => {
      guard attr.sub(5) is Some(tensor) else {
        raise @mtc.InvalidInput("ONNX: missing tensor attribute \{name}")
      }
      ("tensor", @json.to_json(weight_info(tensor)))
    }
    5 => {
      guard attr.sub(6) is Some(graph) else {
        raise @mtc.InvalidInput("ONNX: missing graph attribute \{name}")
      }
      (
        "graph",
        {
          "name": @json.to_json(graph.text(2)),
          "nodes": @json.to_json(graph.all(1).length()),
        },
      )
    }
    6 => ("floats", @json.to_json(float_values(attr, 7)))
    7 => ("ints", Json::array(attr.integers(8).map(json_integer)))
    8 => ("strings", @json.to_json(attr.all(9).map(text_value)))
    9 => ("tensors", @json.to_json(attr.messages(10).map(weight_info)))
    10 => ("graphs", @json.to_json(attr.all(11).length()))
    other => ("attribute-\{other}", Json::null())
  }
  { name, kind, value, }
}

///|
fn json_integer(x : Int64) -> Json {
  Json::number(x.to_double(), repr=x.to_string())
}

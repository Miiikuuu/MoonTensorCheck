// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/plugin/subtool/plugin_base.py. Use JSON
// documents that remain readable by PyYAML's safe multi-document loader.

///|
/// One occurrence of a plugin, identified by its external tensor names.
pub(all) struct Instance {
  inputs : Array[String]
  outputs : Array[String]
  attributes : Map[String, Json]
}

///|
// YAML 1.1 readers need a decimal point and a signed exponent when
// reading scientific notation. Keep integer lexemes including wide IDs.
fn serial_value(value : Json) -> Json {
  match value {
    Number(x, repr~) if x.is_finite() => {
      if repr is Some(raw) && !raw.contains_any(chars=".eE") {
        return value
      }
      let text = repr.unwrap_or_else(() => x.to_string()).to_lower()
      let literal = if text.split_once("e") is Some((coefficient, power)) {
        let mantissa = coefficient.to_owned() +
          (if coefficient.contains(".") { "" } else { ".0" })
        let sign = if power.has_prefix("+") || power.has_prefix("-") {
          ""
        } else {
          "+"
        }
        mantissa + "e" + sign + power.to_owned()
      } else if text.contains(".") {
        text
      } else {
        text + ".0"
      }
      Json::number(x, repr=literal)
    }
    Array(items) => Json::array(items.map(serial_value))
    _ => value
  }
}

///|
pub impl ToJson for Instance with fn to_json(self) {
  let values = Map([])
  for key, value in self.attributes {
    values[key] = serial_value(value)
  }
  {
    "inputs": @json.to_json(self.inputs),
    "outputs": @json.to_json(self.outputs),
    "attributes": Json::object(values),
  }
}

///|
/// Replacement instances from a single plugin. The default domain uses
/// the model's existing opset. Custom domains specify a positive opset.
pub(all) struct Replacement {
  name : String
  op : String
  domain : String
  opset : Int32
  instances : Array[Instance]
}

///|
#derive(FromJson)
priv struct RawInstance {
  inputs : Array[String]
  outputs : Array[String]
  attributes : Map[String, Json]?
}

///|
#derive(FromJson)
priv struct RawPlugin {
  name : String
  op : String
  domain : String?
  opset : Int32?
  instances : Array[RawInstance]
}

///|
pub impl ToJson for Replacement with fn to_json(self) {
  let values : Map[String, Json] = {
    "name": @json.to_json(self.name),
    "op": @json.to_json(self.op),
    "instances": @json.to_json(self.instances),
  }
  if !self.domain.is_empty() {
    values["domain"] = @json.to_json(self.domain)
    values["opset"] = @json.to_json(self.opset)
  }
  Json::object(values)
}

///|
fn check_plugin(
  name : String,
  op : String,
  domain : String,
  opset : Int32,
) -> Unit raise @mtc.InputError {
  guard !name.is_blank() &&
    name != "." &&
    name != ".." &&
    !name.contains_any(chars="/\\:\u0000") &&
    !op.is_blank() &&
    !op.contains("\u0000") &&
    !domain.contains("\u0000") &&
    (domain.is_empty() || !domain.is_blank()) &&
    opset > 0 else {
    raise @mtc.InvalidInput("invalid plugin name, operator domain or opset")
  }
}

///|
fn check_boundary(
  inputs : Array[String],
  outputs : Array[String],
) -> Unit raise @mtc.InputError {
  guard !outputs.is_empty() else {
    raise @mtc.InvalidInput("a plugin requires at least one output")
  }
  let names = Map([])
  for name in inputs {
    guard !name.is_blank() else {
      raise @mtc.InvalidInput("empty plugin input")
    }
    names[name] = true
  }
  for name in outputs {
    guard !name.is_blank() && !names.contains(name) else {
      raise @mtc.InvalidInput(
        "missing, repeated or aliased plugin output \{name}",
      )
    }
    names[name] = true
  }
}

///|
fn Replacement::validate(self : Replacement) -> Unit raise @mtc.InputError {
  check_plugin(self.name, self.op, self.domain, self.opset)
  for instance in self.instances {
    check_boundary(instance.inputs, instance.outputs)
    for name, value in instance.attributes {
      guard !name.is_blank() else {
        raise @mtc.InvalidInput("empty attribute name")
      }
      ignore(@onnx.attribute_value(value))
    }
  }
}

///|
fn plugin_document(doc : Json) -> Replacement raise @mtc.InputError {
  if doc is Object(fields) && fields.get("instances") is Some(Array(values)) {
    for value in values {
      if value is Object(item) && item.get("attributes") is Some(Null) {
        item.remove("attributes")
      }
    }
  }
  let raw : RawPlugin = @json.from_json(doc) catch {
    e => raise @mtc.InvalidInput("invalid plugin config: \{e}")
  }
  let result : Replacement = {
    name: raw.name,
    op: raw.op,
    domain: raw.domain.unwrap_or(""),
    opset: raw.opset.unwrap_or(1),
    instances: raw.instances.map(i => {
      inputs: i.inputs,
      outputs: i.outputs,
      attributes: i.attributes.unwrap_or({}),
    }),
  }
  result.validate()
  result
}

///|
/// Decode JSON or a sequence of JSON documents separated by YAML markers.
/// The CLI also accepts block-style YAML with the optional PyYAML reader.
pub fn parse_config(text : String) -> Array[Replacement] raise @mtc.InputError {
  let docs = []
  let names = Map([])
  for part in text.replace(old="\r\n", new="\n").split("\n---\n") {
    if part.trim().is_empty() {
      continue
    }
    let doc = @json.parse(
      part,
      preserve_number_repr=true,
      reject_duplicate_keys=true,
    ) catch {
      e => raise @mtc.InvalidInput("invalid plugin document: \{e}")
    }
    let values = if doc is Array(items) { items } else { [doc] }
    for value in values {
      let item = plugin_document(value)
      guard !names.contains(item.name) else {
        raise @mtc.InvalidInput("duplicate plugin config: \{item.name}")
      }
      names[item.name] = true
      docs.push(item)
    }
  }
  docs
}

///|
/// Generate a Polygraphy config stream, or a single JSON array if requested.
pub fn encode_config(
  items : ArrayView[Replacement],
  json~ : Bool = false,
) -> String raise @mtc.InputError {
  let docs = []
  let names = Map([])
  for item in items {
    item.validate()
    guard !names.contains(item.name) else {
      raise @mtc.InvalidInput("duplicate plugin config: \{item.name}")
    }
    names[item.name] = true
    if !item.instances.is_empty() {
      docs.push(@json.to_json(item))
    }
  }
  if json {
    return Json::array(docs).stringify(indent=2) + "\n"
  }
  if docs.is_empty() {
    return ""
  }
  docs.map(d => d.stringify(indent=2)).join("\n---\n") + "\n"
}

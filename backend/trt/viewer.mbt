// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from the TensorRT graph extractors in Polygraphy inspect model.
// Export only display metadata. No engine, weight buffers or saved arrays
// are needed to navigate the resulting graph.

///|
fn display_text(
  fields : Map[String, Json],
  key : String,
  fallback~ : String = "",
) -> String raise @mtc.InputError {
  match fields.get(key) {
    None | Some(Null) | Some(String("")) => fallback
    Some(String(s)) => s
    _ => raise @mtc.InvalidInput("expected a string for TensorRT \{key}")
  }
}

///|
fn display_dimensions(value : Json, values~ : Bool = false) -> Bool {
  value is Array(dims) &&
  dims.all(d => {
    d is Number(n, ..) && n.is_finite() && n == n.trunc() && (values || n >= -1)
  })
}

///|
#derive(FromJson, ToJson)
priv struct DisplayStatistics {
  shape : Array[Int32]
  dtype : String
  count : Int32
  min : Json
  max : Json
  avg : Json
}

///|
fn display_statistics(value : Json) -> Json raise @mtc.InputError {
  let stats : DisplayStatistics = @json.from_json(value) catch {
    e => raise @mtc.InvalidInput("invalid TensorStatistics: \{e}")
  }
  guard !stats.dtype.is_blank() &&
    @mtc.element_count(
      "TensorStatistics",
      ReadOnlyArray::from_array(stats.shape),
    ) ==
    stats.count else {
    raise @mtc.InvalidInput("invalid TensorStatistics sample metadata")
  }
  for item in [stats.min, stats.max, stats.avg] {
    let valid = match item {
      Null => stats.count == 0
      Number(n, ..) => stats.count > 0 && n.is_finite()
      String("NaN" | "Inf" | "-Inf") => stats.count > 0
      _ => false
    }
    guard valid else {
      raise @mtc.InvalidInput("invalid TensorStatistics measurement")
    }
  }
  @json.to_json(stats)
}

///|
fn InspectorPort::view(self : InspectorPort) -> Json raise @mtc.InputError {
  let fields = self.fields
  // TensorRT 11 separates the datatype and format. Retain the full text
  // because a reformat layer can expose the same name in several layouts.
  let combined = display_text(fields, "Format/Datatype")
  let format = if combined.is_empty() {
    [display_text(fields, "Datatype"), display_text(fields, "Format")]
    .filter(s => !s.is_empty())
    .join(" ")
  } else {
    combined
  }
  let shape = fields.get("Dimensions").unwrap_or(Json::null())
  guard shape is Null || display_dimensions(shape) else {
    raise @mtc.InvalidInput("invalid Dimensions for \{self.name}")
  }
  let statistics = match fields.get("TensorStatistics") {
    None => Json::null()
    Some(value) => display_statistics(value)
  }
  {
    "name": Json::string(self.name),
    "dtype": Json::string(format),
    "shape": shape,
    "location": Json::string(display_text(fields, "Location")),
    "statistics": statistics,
  }
}

///|
fn InspectorLayer::view(
  self : InspectorLayer,
  index : Int32,
) -> Json raise @mtc.InputError {
  let fields = self.fields
  let attributes : Array[Json] = []
  for
    key in [
      "Origin", "Metadata", "TacticValue", "TacticName", "StreamId", "ParameterType",
      "ParameterSubType", "Operation",
    ] {
    if fields.get(key) is Some(value) && !(value is (Null | String(""))) {
      attributes.push({ "name": Json::string(key), "value": value })
    }
  }
  {
    "index": @json.to_json(index),
    "name": Json::string(display_text(fields, "Name")),
    "op": Json::string(display_text(fields, "LayerType", fallback="Unknown")),
    "domain": "TensorRT",
    "inputs": @json.to_json(self.inputs.map(p => p.name)),
    "outputs": @json.to_json(self.outputs.map(p => p.name)),
    "input_ports": Json::array(self.inputs.map(p => p.view())),
    "output_ports": Json::array(self.outputs.map(p => p.view())),
    "attributes": Json::array(attributes),
  }
}

///|
fn display_bindings(
  report : Map[String, Json],
  key : String,
) -> Json raise @mtc.InputError {
  let entries = report.get(key).unwrap_or(Json::array([]))
  guard entries is Array(items) else {
    raise @mtc.InvalidInput("invalid TensorRT \{key} list")
  }
  let result : Array[Json] = []
  for item in items {
    guard item is Object(fields) &&
      fields.get("name") is Some(String(name)) &&
      fields.get("shape") is Some(shape) &&
      display_dimensions(shape) else {
      raise @mtc.InvalidInput("invalid TensorRT \{key} binding")
    }
    result.push({
      "name": Json::string(name),
      "shape": shape,
      "dtype": Json::string(display_text(fields, "dtype")),
      "format": Json::string(display_text(fields, "format")),
    })
  }
  Json::array(result)
}

///|
fn display_profiles(report : Map[String, Json]) -> Json raise @mtc.InputError {
  let profiles = report.get("profiles").unwrap_or(Json::array([]))
  guard profiles is Array(items) else {
    raise @mtc.InvalidInput("invalid TensorRT profiles")
  }
  let result = []
  for item in items {
    guard item is Object(inputs) else {
      raise @mtc.InvalidInput("invalid TensorRT profile")
    }
    let profile = Map([])
    for name, range in inputs {
      guard range is Object(shapes) else {
        raise @mtc.InvalidInput("invalid TensorRT profile for \{name}")
      }
      let limits = Map([])
      for key in ["min", "opt", "max"] {
        guard shapes.get(key) is Some(dims) && display_dimensions(dims) else {
          raise @mtc.InvalidInput("invalid TensorRT profile \{key} for \{name}")
        }
        limits[key] = dims
        let values_key = key + "_values"
        if shapes.get(values_key) is Some(values) {
          guard display_dimensions(values, values=true) else {
            raise @mtc.InvalidInput(
              "invalid TensorRT profile \{values_key} for \{name}",
            )
          }
          limits[values_key] = values
        }
      }
      profile[name] = Json::object(limits)
    }
    result.push(Json::object(profile))
  }
  Json::array(result)
}

///|
fn display_sample(document : Map[String, Json]) -> Json raise @mtc.InputError {
  guard document.get("TensorInfo") is Some(value) else { return Json::null() }
  guard value is Object(fields) &&
    fields.get("source") is Some(String("MoonTensorCheck")) &&
    fields.get("runner") is Some(Null | String(_)) &&
    fields.get("iteration") is Some(Number(iteration, ..)) &&
    iteration.is_finite() &&
    iteration >= 0 &&
    iteration == iteration.trunc() &&
    fields.get("unmatched_tensors") is Some(Array(names)) &&
    names.all(s => s is String(_)) else {
    raise @mtc.InvalidInput("invalid TensorInfo in saved inspector")
  }
  {
    "runner": fields["runner"],
    "iteration": fields["iteration"],
    "unmatched_tensors": fields["unmatched_tensors"],
  }
}

///|
/// Export a standalone HTML view of a TensorRT inspection. Accept a detailed
/// engine report, its inspector alone, or a parsed network. The original
/// report is unchanged. Reading saved JSON needs no TensorRT runtime.
pub fn visualize(report : Json) -> String raise @mtc.InputError {
  guard report is Object(fields) &&
    ["inspector", "Layers", "layers"].filter(k => fields.contains(k)).length() ==
    1 else {
    raise @mtc.InvalidInput(
      "expected one TensorRT inspection or parsed network",
    )
  }
  if fields.contains("layers") {
    let model = onnx_like_from_network(report)
    return @graphview.render(@json.to_json(model.info()), Network)
  }
  let raw = fields.get("inspector").unwrap_or(report)
  guard raw is Object(document) else {
    raise @mtc.InvalidInput("expected a TensorRT inspector object")
  }
  let layers = detailed_layers(document)
  let nodes = []
  for i, layer in layers {
    nodes.push(layer.view(i))
  }
  let bindings = document.get("Bindings").unwrap_or(Json::array([]))
  guard bindings is Array(names) && names.all(t => t is String(_)) else {
    raise @mtc.InvalidInput("invalid TensorRT Bindings")
  }
  let memory = fields.get("device_memory").unwrap_or(Json::null())
  guard memory is Null ||
    (
      memory is Number(bytes, ..) &&
      bytes.is_finite() &&
      bytes >= 0 &&
      bytes.trunc() == bytes
    ) else {
    raise @mtc.InvalidInput("invalid TensorRT device memory size")
  }
  @graphview.render(
    {
      "name": Json::string(
        display_text(fields, "name", fallback="Engine layers"),
      ),
      "inputs": display_bindings(fields, "inputs"),
      "outputs": display_bindings(fields, "outputs"),
      "profiles": display_profiles(fields),
      "device_memory": memory,
      "bindings": bindings,
      "sample": display_sample(document),
      "nodes": Json::array(nodes),
    },
    Engine,
  )
}

// SPDX-License-Identifier: Apache-2.0

///|
// Keep a reference to the original fields. Unknown TensorRT attributes must
// survive round trips, and the same name can have different layouts per port.
priv struct InspectorPort {
  name : String
  fields : Map[String, Json]
}

///|
priv struct InspectorLayer {
  fields : Map[String, Json]
  inputs : Array[InspectorPort]
  outputs : Array[InspectorPort]
}

///|
fn inspector_ports(
  fields : Map[String, Json],
  index : Int32,
  key : String,
) -> Array[InspectorPort] raise @mtc.InputError {
  let ports = []
  match fields.get(key) {
    None | Some(Null) => ()
    Some(Array(items)) =>
      for entry in items {
        guard entry is Object(port) &&
          port.get("Name") is Some(String(name)) &&
          !name.is_blank() &&
          !name.contains("\u0000") else {
          raise @mtc.InvalidInput("invalid layer \{index} \{key} tensor")
        }
        ports.push({ name, fields: port, })
      }
    _ => raise @mtc.InvalidInput("invalid layer \{index} \{key} list")
  }
  ports
}

///|
// Both annotation and visualization need an actual data flow. Engines can
// include control operations without any ports among otherwise detailed layers.
fn detailed_layers(
  document : Map[String, Json],
) -> Array[InspectorLayer] raise @mtc.InputError {
  guard document.get("Layers") is Some(Array(layers)) else {
    raise @mtc.InvalidInput("expected a TensorRT inspector Layers array")
  }
  let result : Array[InspectorLayer] = []
  for i, layer in layers {
    guard layer is Object(fields) else {
      raise @mtc.InvalidInput(
        "expected detailed layer \{i}, build with --profiling-verbosity detailed",
      )
    }
    result.push({
      fields,
      inputs: inspector_ports(fields, i, "Inputs"),
      outputs: inspector_ports(fields, i, "Outputs"),
    })
  }
  guard result.any(l => !l.inputs.is_empty() || !l.outputs.is_empty()) else {
    raise @mtc.InvalidInput(
      "missing layer ports, build with --profiling-verbosity detailed",
    )
  }
  result
}

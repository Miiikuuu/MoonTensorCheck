// SPDX-License-Identifier: Apache-2.0

///|
/// Construct an ONNX-shaped network for visualization. Preserve supplied
/// node order, including back edges and outputless control nodes. The caller
/// supplies layer attributes and tensor metadata, without any weight payloads.
/// Operators need not belong to a standard ONNX opset. Never execute the
/// result or use it to rebuild a model.
pub fn graph_snapshot(
  name : String,
  nodes : ArrayView[NodeSpec],
  inputs~ : ArrayView[@mtc.TensorSpec],
  outputs~ : ArrayView[@mtc.TensorSpec],
  values~ : ArrayView[@mtc.TensorSpec] = [],
) -> Model raise @mtc.InputError {
  let metadata : Message = { fields: [{ tag: 2, value: Number(17), }], }
  let header : Message = {
    fields: [
      { tag: 1, value: Number(9), },
      { tag: 2, value: string_value("MoonTensorCheck"), },
      {
        tag: 6,
        value: string_value(
          "Visualization only. This graph contains backend-specific operators and omits weight data.",
        ),
      },
      { tag: 7, value: Blob(b""[:]), },
      { tag: 8, value: metadata.nested(), },
    ],
  }
  let graph : Message = { fields: [{ tag: 2, value: string_value(name), }], }
  let declared = Map([])
  for (tag, ports) in [(11, inputs), (12, outputs), (13, values)] {
    let seen = Map([])
    for port in ports {
      guard !port.name.is_blank() &&
        !seen.contains(port.name) &&
        !(tag == 13 && declared.contains(port.name)) else {
        raise @mtc.InvalidInput(
          "missing or duplicate snapshot tensor: \{port.name}",
        )
      }
      seen[port.name] = true
      let code = match port.dtype {
        "float8e4m3fn" => 17
        "int4" => 22
        "float4e2m1" => 23
        _ => {
          guard @mtc.DataType::parse(port.dtype) is Some(dtype) else {
            raise @mtc.InvalidInput("unsupported snapshot type: \{port.dtype}")
          }
          dtype.onnx()
        }
      }
      graph.fields.push({ tag, value: typed_port_value(port, code), })
      declared[port.name] = true
    }
  }
  let defined = Map([])
  for input in inputs {
    defined[input.name] = true
  }
  for node in nodes {
    for output in node.outputs {
      if !output.is_empty() {
        guard !defined.contains(output) else {
          raise @mtc.InvalidInput("duplicate snapshot producer for '\{output}'")
        }
        defined[output] = true
      }
    }
    for ports in [node.inputs, node.outputs] {
      for port in ports {
        guard port.is_empty() || declared.contains(port) else {
          raise @mtc.InvalidInput("missing snapshot metadata for '\{port}'")
        }
      }
    }
    guard node.domain.is_empty() else {
      raise @mtc.InvalidInput("expected an empty snapshot operator domain")
    }
    graph.fields.push({
      tag: 1,
      value: make_node(
        node.op,
        node.inputs,
        node.outputs,
        node.name,
        node.domain,
        node.attributes,
        allow_no_outputs=true,
      ),
    })
  }
  for name, _ in declared {
    guard defined.contains(name) else {
      raise @mtc.InvalidInput("missing snapshot producer for '\{name}'")
    }
  }
  assemble(header, graph)
}

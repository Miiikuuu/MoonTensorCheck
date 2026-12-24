// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/trt/loader.py OnnxLikeFromNetwork.
// The native parser supplies tensor metadata, never the weight buffers.

///|
#derive(FromJson, Eq)
priv struct NetworkPort {
  name : String
  dtype : String
  shape : Array[Int32]
}

///|
fn NetworkPort::spec(
  self : NetworkPort,
) -> @mtc.TensorSpec raise @mtc.InputError {
  let dtype = match self.dtype {
    "fp8" => "float8e4m3fn"
    "fp4" => "float4e2m1"
    _ => self.dtype
  }
  let shape : Array[@mtc.Dimension] = self.shape.map(d => {
    match d {
      -1 => Dynamic
      n if n >= 0 => Fixed(n)
      _ =>
        raise @mtc.InvalidInput("invalid TensorRT dimension for \{self.name}")
    }
  })
  @mtc.spec(self.name, dtype, shape)
}

///|
#derive(FromJson)
priv struct NetworkLayer {
  name : String
  op : String
  inputs : Array[String]
  outputs : Array[NetworkPort]
  attributes : Map[String, Json]
}

///|
#derive(FromJson)
priv struct NetworkInfo {
  name : String
  inputs : Array[NetworkPort]
  outputs : Array[NetworkPort]
  layers : Array[NetworkLayer]
}

///|
/// Convert a network description from network() into an ONNX-like snapshot.
/// This works offline with saved inspection JSON from a compatible module.
/// TensorRT operation names, edges, shapes and selected parameters are
/// preserved. Weights are omitted. Use the result for visualization only.
pub fn onnx_like_from_network(
  network : Json,
) -> @onnx.Model raise @mtc.InputError {
  let info : NetworkInfo = @json.from_json(network) catch {
    e => raise @mtc.InvalidInput("invalid TensorRT network description: \{e}")
  }
  let inputs = info.inputs.map(port => port.spec())
  let outputs = info.outputs.map(port => port.spec())
  let values = []
  let boundaries = Map([])
  for port in info.inputs {
    boundaries[port.name] = port
  }
  for port in info.outputs {
    guard boundaries.get(port.name).unwrap_or(port) == port else {
      raise @mtc.InvalidInput("inconsistent TensorRT metadata for \{port.name}")
    }
    boundaries[port.name] = port
  }
  let nodes : Array[@onnx.NodeSpec] = []
  for layer in info.layers {
    let attributes : Map[String, @onnx.AttributeValue] = Map([])
    for key, value in layer.attributes {
      attributes[key] = match value {
        True => Integer(1)
        False => Integer(0)
        _ => @onnx.attribute_value(value)
      }
    }
    let names = []
    for port in layer.outputs {
      names.push(port.name)
      if boundaries.get(port.name) is Some(edge) {
        guard edge == port else {
          raise @mtc.InvalidInput(
            "inconsistent TensorRT output metadata for \{port.name}",
          )
        }
      } else {
        values.push(port.spec())
      }
    }
    nodes.push({
      name: layer.name,
      op: layer.op,
      domain: "",
      inputs: layer.inputs,
      outputs: names,
      attributes,
    })
  }
  @onnx.graph_snapshot(info.name, nodes, inputs~, outputs~, values~)
}

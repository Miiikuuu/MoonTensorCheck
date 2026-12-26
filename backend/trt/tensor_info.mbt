// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy TensorInfo and graph_data_from_trt_engine.
// Keep values numeric when possible and record the selected sample.

///|
// An optional MoonBit value encodes as [] or [value]. Inspector readers
// expect scalar measurements and JSON null for an empty tensor.
fn measurement(x : Double?) -> Json {
  match x {
    Some(value) => @json.to_json(value)
    None => Json::null()
  }
}

///|
// NumPy min/max/mean propagate NaN. A single sign of infinity dominates
// the mean. Empty tensors have no extrema and are still useful to inspect.
fn inspector_statistics(t : @mtc.TensorSummary) -> Json {
  let mut low = measurement(t.minimum)
  let mut high = measurement(t.maximum)
  let mut avg = measurement(t.mean)
  if t.nan_count > 0 {
    low = "NaN"
    high = "NaN"
    avg = "NaN"
  } else if t.negative_inf > 0 || t.positive_inf > 0 {
    if t.negative_inf > 0 {
      low = "-Inf"
    }
    if t.positive_inf > 0 {
      high = "Inf"
    }
    if t.finite == 0 {
      if t.negative_inf == 0 {
        low = "Inf"
      } else if t.positive_inf == 0 {
        high = "-Inf"
      }
    }
    avg = if t.negative_inf > 0 && t.positive_inf > 0 {
      "NaN"
    } else if t.negative_inf > 0 {
      "-Inf"
    } else {
      "Inf"
    }
  }
  {
    "min": low,
    "max": high,
    "avg": avg,
    "count": @json.to_json(t.count),
    "dtype": @json.to_json(t.dtype),
    "shape": @json.to_json(t.shape),
  }
}

///|
/// Return a new detailed TensorRT inspector document with TensorStatistics
/// on matching Inputs and Outputs. Use the first runner's first iteration
/// or a single tensor file. The source inspector and tensor data are unchanged.
/// No engine or CUDA libraries are needed when the inspector JSON is saved.
pub fn combine_tensor_info(
  inspector : Json,
  data : @mtc.Dataset,
) -> Json raise @mtc.InputError {
  guard inspector is Object(document) &&
    document.get("Layers") is Some(Array(layers)) else {
    raise @mtc.InvalidInput("expected a TensorRT inspector Layers array")
  }
  let (tensors, runner) : (@mtc.Tensors, Json) = match data {
    Runs(runs) => {
      // RunResults is a validated, nonempty matrix.
      let first = runs.runners[0]
      (first.iterations[0].outputs, Json::string(first.name))
    }
    Outputs(tensors) => (tensors, Json::null())
    Inputs(_) =>
      raise @mtc.InvalidInput(
        "tensor information requires outputs or run results",
      )
  }
  let values = @mtc.inspect_data(Outputs(tensors)).samples[0].tensors
  let stats = Map([])
  for value in values {
    stats[value.name] = inspector_statistics(value)
  }
  let seen = Map([])
  let mut ports = 0
  let mut matched_ports = 0
  let annotated = []
  let prior = document.get("TensorInfo") is Some(Object(info)) &&
    info.get("source") == Some(Json::string("MoonTensorCheck"))
  guard prior || !document.contains("TensorInfo") else {
    raise @mtc.InvalidInput("inspector already contains unrelated TensorInfo")
  }
  for i, layer in layers {
    guard layer is Object(fields) else {
      raise @mtc.InvalidInput(
        "expected detailed layer \{i}, build with --profiling-verbosity detailed",
      )
    }
    let copy = fields.copy()
    for key in ["Inputs", "Outputs"] {
      match fields.get(key) {
        None | Some(Null) => ()
        Some(Array(items)) => {
          let updated = []
          for entry in items {
            guard entry is Object(port) &&
              port.get("Name") is Some(String(name)) &&
              !name.is_blank() &&
              !name.contains("\u0000") else {
              raise @mtc.InvalidInput("invalid layer \{i} \{key} tensor")
            }
            guard prior || !port.contains("TensorStatistics") else {
              raise @mtc.InvalidInput("existing tensor statistics for \{name}")
            }
            ports += 1
            let annotated_port = port.copy()
            annotated_port.remove("TensorStatistics")
            if stats.get(name) is Some(summary) {
              matched_ports += 1
              seen[name] = true
              annotated_port["TensorStatistics"] = summary
            }
            updated.push(Json::object(annotated_port))
          }
          copy[key] = Json::array(updated)
        }
        _ => raise @mtc.InvalidInput("invalid layer \{i} \{key} list")
      }
    }
    annotated.push(Json::object(copy))
  }
  guard ports > 0 else {
    raise @mtc.InvalidInput(
      "missing layer ports, build with --profiling-verbosity detailed",
    )
  }
  let unmatched = values.filter(t => !seen.contains(t.name)).map(t => t.name)
  let result = document.copy()
  result["Layers"] = Json::array(annotated)
  result["TensorInfo"] = {
    "source": "MoonTensorCheck",
    "runner": runner,
    "iteration": 0,
    "matched_tensors": @json.to_json(seen.length()),
    "matched_ports": @json.to_json(matched_ports),
    "total_ports": @json.to_json(ports),
    "unmatched_tensors": @json.to_json(unmatched),
  }
  Json::object(result)
}

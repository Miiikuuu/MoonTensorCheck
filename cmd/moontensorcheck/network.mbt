// SPDX-License-Identifier: Apache-2.0

///|
// Use the same serializer and exclusive file creation for a live network
// and a saved network description, without trying to execute the result.
async fn GraphFiles::save_network_view(
  self : GraphFiles,
  target : String,
  network : Json,
  json~ : Bool,
) -> Int32 {
  let view = @trt.onnx_like_from_network(network)
  self.save(target, view)
  if json {
    let report : Json = {
      "format": "onnx-like-trt-network",
      "visualization_only": true,
      "name": @json.to_json(view.info().name),
      "layers": @json.to_json(view.info().nodes.length()),
    }
    println(report.stringify())
  } else {
    println(
      "saved \{target} for visualization only (TensorRT layers, no weights)",
    )
  }
  0
}

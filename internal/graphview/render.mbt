// SPDX-License-Identifier: Apache-2.0

///|
/// Graphs share the same controls but expose different metadata.
pub(all) enum Kind {
  Onnx
  Network
  Engine
}

///|
/// Produce a self-contained document. Insert only constant titles and code
/// before the JSON, so strings in the graph never become template directives.
/// An escaped '<' keeps even a literal closing script tag inside the payload.
pub fn render(data : Json, kind : Kind) -> String {
  let (id, title) = match kind {
    Onnx => ("onnx", "ONNX graph")
    Network => ("network", "TensorRT network")
    Engine => ("engine", "TensorRT engine")
  }
  viewer_html
  .replace(old="__KIND__", new=id)
  .replace_all(old="__TITLE__", new=title)
  .replace(old="__VIEWER_JS__", new=viewer_script)
  .replace(
    old="__MODEL__",
    new=data.stringify().replace_all(old="<", new="\\u003c"),
  )
}

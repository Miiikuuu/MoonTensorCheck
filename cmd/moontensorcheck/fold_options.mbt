// SPDX-License-Identifier: Apache-2.0

///|
priv struct FoldOptions {
  fold_shapes : Bool
  per_pass : Bool
  passes : Int32?
  threshold : Int32?
}

///|
fn byte_count(s : String) -> Int32 raise @mtc.InputError {
  let scale = match s.to_upper() {
    text if text.has_suffix("K") => 1024
    text if text.has_suffix("M") => 1024 * 1024
    text if text.has_suffix("G") => 1024 * 1024 * 1024
    _ => 1
  }
  let raw = if scale == 1 { s[:] } else { s[:s.length() - 1] }
  let count = @string.parse_int(raw) catch {
    _ => raise @mtc.InvalidInput("invalid byte count: \{s}")
  }
  guard count >= 0 && count <= @int.MAX_VALUE / scale else {
    raise @mtc.InvalidInput("byte count out of range: \{s}")
  }
  count * scale
}

///|
fn FoldOptions::apply(
  self : FoldOptions,
  source : @onnx.Model,
) -> @onnx.Model raise @mtc.InputError {
  let mut graph = source
  let limit = self.passes.unwrap_or(@int.MAX_VALUE)
  for _ in 0..<limit {
    if self.fold_shapes &&
      self.per_pass &&
      graph.info().nodes.any(n => n.op == "Shape") {
      graph = infer_graph(graph)
    }
    let count = graph.info().nodes.length()
    let updated = @onnxrt.fold_constants(
      graph,
      settings=@onnxrt.options(threads=1),
      fold_shapes=self.fold_shapes,
      size_threshold?=self.threshold,
    )
    graph = updated
    if graph.info().nodes.length() >= count || graph.info().nodes.is_empty() {
      break
    }
  }
  graph
}

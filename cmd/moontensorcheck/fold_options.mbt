// SPDX-License-Identifier: Apache-2.0

///|
priv struct FoldOptions {
  fold_shapes : Bool
  partitioning : @onnx.FoldPartitioning?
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
async fn FoldOptions::apply(
  self : FoldOptions,
  source : @onnx.Model,
  static_onnx~ : Bool,
) -> @onnx.Model {
  let mut graph = source
  let mut failures = 0
  let mut first = None
  let mut refresh = self.per_pass && self.fold_shapes
  let limit = self.passes.unwrap_or(@int.MAX_VALUE)
  for pass in 0..<limit {
    // Static inference already ran on the source during graph editing.
    if refresh &&
      (!static_onnx || pass > 0) &&
      graph.info().nodes.any(n => n.op == "Shape") {
      graph = if static_onnx {
        infer_static_graph(graph)
      } else {
        infer_graph(graph) catch {
          @mtc.InvalidInput(message) => {
            guard self.partitioning is Some(_) else {
              raise @mtc.InvalidInput(message)
            }
            // A rejected whole-graph shape probe must not prevent isolated
            // evaluation of unrelated constant regions. Keep declared types.
            @stdio.stderr.text.write(
              "warning: using declared shapes during partitioned folding: \{message}\n",
            )
            refresh = false
            graph
          }
        }
      }
    }
    let count = graph.info().nodes.length()
    let updated = @onnxrt.fold_constants(
      graph,
      settings=@onnxrt.options(threads=1),
      fold_shapes=self.fold_shapes,
      size_threshold?=self.threshold,
      partitioning?=self.partitioning,
      on_failure=(names, reason) => {
        if first is None {
          first = Some("\{@json.to_json(names).stringify()} \{reason}")
        }
        failures += 1
      },
    )
    graph = updated
    if graph.info().nodes.length() >= count || graph.info().nodes.is_empty() {
      break
    }
  }
  if first is Some(example) {
    @stdio.stderr.text.write(
      "warning: \{failures} failed constant evaluation(s), first output group \{example}\n",
    )
  }
  graph
}

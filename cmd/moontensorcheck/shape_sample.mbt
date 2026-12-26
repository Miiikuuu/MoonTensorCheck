// SPDX-License-Identifier: Apache-2.0

///|
priv enum ShapeSample {
  Generate(Generation)
  Load(Array[String])
  Script(InputScript)
}

///|
fn shape_sample(
  command : String,
  force : Bool,
  generation : Generation,
  saved : Array[String]?,
  script : InputScript?,
) -> ShapeSample? raise @mtc.InputError {
  if !force {
    guard generation.is_empty() && saved is None && script is None else {
      raise @mtc.InvalidInput(
        "sample options require --force-fallback-shape-inference",
      )
    }
    return None
  }
  guard command is ("sanitize" | "extract") else {
    raise @mtc.InvalidInput(
      "--force-fallback-shape-inference requires surgeon sanitize or extract",
    )
  }
  match (saved, script) {
    (None, None) => Some(Generate(generation))
    (Some(paths), None) if generation.is_empty() => Some(Load(paths))
    (None, Some(loader)) if generation.is_empty() => Some(Script(loader))
    _ => raise @mtc.InvalidInput("choose one source for the shape sample")
  }
}

///|
// Avoid the comparison runner's lookahead. A shape probe never needs a
// second scripted feed or a full batch of indexed inputs.
async fn ShapeSample::first(
  self : ShapeSample,
  graph : @onnx.Model,
) -> @mtc.Tensors {
  match self {
    Generate(generation) => generation.loader(graph.input_metadata()).sample(0)
    Load(paths) => {
      let reader = input_replay(paths)
      defer reader.close()
      reader.next(max_iterations=1)
    }
    Script(script) => {
      let loader = script.open()
      defer loader.close()
      guard loader.next() is Some(row) else {
        raise @mtc.InvalidInput("input script returned no samples")
      }
      row
    }
  }
}

///|
async fn ShapeSample::specialize(
  self : ShapeSample,
  graph : @onnx.Model,
  targets : Array[String]?,
) -> @onnx.Model {
  let feed = self.first(graph)
  // A former graph output can become an intermediate of the extracted
  // subgraph. Drop stale shapes on both kinds of declarations before
  // annotating just the cut points and original inputs from this feed.
  let source = if targets is Some(_) {
    graph.clear_inferred_shapes()
  } else {
    graph
  }
  @onnxrt.fallback_inference(
    source,
    feed,
    outputs?=targets,
    settings=@onnxrt.options(threads=1),
  )
}

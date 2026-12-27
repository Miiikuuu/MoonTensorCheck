// SPDX-License-Identifier: Apache-2.0

///|
// Keep parsing independent of file access and backend activation. Rendering
// a run script and executing it use the same validated runner selection.
priv struct RunnerPlan {
  selected : Array[RunnerSpec]
  names : Array[String]
  frameworks : FrameworkArgs
  directory : String?
  backend : BackendOptions
  trt : TrtArgs
  rtx : RtxArgs
  edits : GraphEdits?
}

///|
priv struct GraphEdits {
  marked : Array[String]?
  bounds : Map[String, Int64]?
  half : Bool
  omitted : Array[String]?
  by_type : Array[String]?
  separate_outputs : Bool
}

///|
async fn RunnerPlan::graphs(
  self : RunnerPlan,
  only : Int32?,
) -> (Map[String, Bytes], Map[String, Bytes]) {
  let prepared = Map([])
  guard self.edits is Some(edits) else { return (prepared, prepared) }
  let trt_graphs = if edits.separate_outputs { Map([]) } else { prepared }
  let { marked, bounds, half, omitted, by_type, .. } = edits
  for i, spec in self.selected {
    if only is Some(index) && i != index {
      continue
    }
    let path = spec.path
    if spec.kind is (Pyt | Tf | Ascend) ||
      engine_path(path) ||
      prepared.contains(path) {
      continue
    }
    let source = load_graph(path, directory?=self.directory)
    let model = if bounds is Some(limits) {
      source.set_upper_bound(limits)
    } else {
      source
    }
    let graph = if half { half_graph(model) } else { model }
    if edits.separate_outputs &&
      (bounds is Some(_) || half || self.directory is Some(_)) &&
      self.selected.any(s => s.path == path && s.kind is Trt) {
      trt_graphs[path] = graph.serialize()
    }
    if marked is None && omitted is None && by_type is None {
      prepared[path] = graph.serialize()
      continue
    }
    let keys = graph.select_outputs(
      names?=marked,
      types?=by_type,
      exclude?=omitted,
    )
    prepared[path] = graph.mark_outputs(keys, allow_untyped=true).serialize()
  }
  (prepared, trt_graphs)
}

///|
async fn RunnerPlan::build(
  self : RunnerPlan,
  generation : Generation,
  load_inputs : Array[String],
  only? : Int32,
) -> Array[@base.Runner] {
  let (prepared, trt_graphs) = self.graphs(only)
  let { backend, trt, .. } = self
  let runners = []
  for i, spec in self.selected {
    if only is Some(index) && i != index {
      continue
    }
    let path = spec.path
    let kind = spec.kind
    let prefix = kind.prefix()
    let name = if self.names.is_empty() {
      "\{prefix}-\{i}"
    } else {
      self.names[i]
    }
    if kind is Ascend {
      runners.push(
        @ascend.runner(path, name~, settings=backend.ascend_options(index=i)),
      )
    } else if kind is Pyt {
      runners.push(@pyt.runner(self.frameworks.torch(path), name~))
    } else if kind is Tf {
      runners.push(@tf.runner(self.frameworks.tensorflow(path), name~))
    } else if kind is PluginRef {
      let model = match prepared.get(path) {
        Some(bytes) => @onnx.parse(bytes)
        None => load_graph(path, directory?=self.directory)
      }
      runners.push(@pluginref.runner(model, name~))
    } else if kind is Rtx {
      runners.push(
        self.rtx.runner(
          path,
          name,
          trt,
          backend.device_for(i),
          generation.shapes,
        ),
      )
    } else if kind is Trt {
      let settings = trt.settings(backend.device_for(i))
      let source : @trt.Source = match trt_graphs.get(path) {
        None => File(path)
        Some(bytes) => Memory(bytes)
      }
      let engine = if !engine_path(path) {
        let result = trt.build_engine(
          source,
          settings,
          generation,
          trt.values.get("--save-engine"),
          inputs=load_inputs,
        )
        @trt.Source::Memory(result.engine)
      } else {
        source
      }
      runners.push(@trt.runner(engine, name~, settings~))
    } else {
      let model : @onnxrt.Model = match prepared.get(path) {
        None => File(path)
        Some(bytes) => Memory(bytes)
      }
      runners.push(
        @onnxrt.runner(
          model,
          name~,
          settings=backend.options(
            index=i,
            with_npu=self.selected.any(s => s.kind is Ascend),
          ),
        ),
      )
    }
  }
  runners
}

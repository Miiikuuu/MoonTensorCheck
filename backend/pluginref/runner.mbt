// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/pluginref/runner.py and references.py.
// Bind kernels per session, and release intermediates at their last reader.

///|
priv struct Kernel {
  run : (@onnx.Node, ArrayView[@mtc.Tensor?]) -> Array[@mtc.Tensor] raise @mtc.InputError
}

///|
/// A local table of CPU implementations keyed by ONNX domain and operator.
struct Registry {
  domains : Map[String, Map[String, Kernel]]
}

///|
/// Start with the three Polygraphy reference implementations or an empty
/// table. Each caller owns its table. No process-global plugins are loaded.
pub fn registry(defaults~ : Bool = true) -> Registry {
  let domains = Map([])
  if defaults {
    let builtins : Map[String, Kernel] = {
      "Identity": { run: identity, },
      "InstanceNormalization": { run: instance_normalization, },
      "MeanVarianceNormalization": { run: mean_variance_normalization, },
    }
    domains[""] = builtins
  }
  { domains, }
}

///|
/// Register a function returning outputs in node order. Optional missing
/// inputs are None. The runner assigns graph output names to the returned
/// tensors. Changes apply the next time a runner activates.
pub fn Registry::register(
  self : Registry,
  op : String,
  evaluate : (@onnx.Node, ArrayView[@mtc.Tensor?]) -> Array[@mtc.Tensor] raise @mtc.InputError,
  domain~ : String = "",
  replace~ : Bool = false,
) -> Unit raise @mtc.InputError {
  guard !op.is_blank() else {
    raise @mtc.InvalidInput("expected a reference operator name")
  }
  if !self.domains.contains(domain) {
    self.domains[domain] = Map([])
  }
  let table = self.domains[domain]
  guard replace || !table.contains(op) else {
    raise @mtc.InvalidInput("reference already registered for \{domain}::\{op}")
  }
  table[op] = { run: evaluate, }
}

///|
priv struct Step {
  node : @onnx.Node
  kernel : Kernel
  release : Array[String]
}

///|
priv struct Program {
  steps : Array[Step]
  weights : Map[String, @mtc.Tensor]
  outputs : ReadOnlyArray[@onnx.TensorInfo]
}

///|
fn Program::infer(
  self : Program,
  feed : @mtc.Tensors,
) -> @mtc.IterationResult raise @mtc.InputError {
  let values = self.weights.copy()
  for t in feed.tensors() {
    values[t.name] = t
  }
  for step in self.steps {
    let n = step.node
    let inputs = []
    for name in n.inputs {
      if name.is_empty() {
        inputs.push(None)
      } else if values.get(name) is Some(t) {
        inputs.push(Some(t))
      } else {
        raise @mtc.InvalidInput("\{n.label()}: missing input \{name}")
      }
    }
    let results = (step.kernel.run)(n, inputs) catch {
      @mtc.InvalidInput(message) =>
        raise @mtc.InvalidInput("\{n.label()}: \{message}")
    }
    guard results.length() == n.outputs.length() else {
      raise @mtc.InvalidInput(
        "\{n.label()}: expected \{n.outputs.length()} outputs, got \{results.length()}",
      )
    }
    for i, name in n.outputs {
      if name.is_empty() {
        continue
      }
      let tensor = { ..results[i], name, }
      ignore(@mtc.from_tensors([tensor]))
      values[name] = tensor
    }
    for name in step.release {
      values.remove(name)
    }
  }
  let outputs = []
  for port in self.outputs {
    guard values.get(port.name) is Some(t) else {
      raise @mtc.InvalidInput("missing reference output \{port.name}")
    }
    guard port.dtype == "undefined" || port.dtype == t.dtype else {
      raise @mtc.InvalidInput(
        "\{port.name}: expected \{port.dtype}, got \{t.dtype}",
      )
    }
    if port.shape is Some(dims) {
      guard dims.length() == t.shape.length() else {
        raise @mtc.InvalidInput(
          "\{port.name}: unexpected reference output rank",
        )
      }
      for i, d in dims {
        if d is Fixed(n) && t.shape[i] != n {
          raise @mtc.InvalidInput(
            "\{port.name}: expected dimension \{i} to be \{n}",
          )
        }
      }
    }
    outputs.push(t)
  }
  { outputs: @mtc.from_tensors(outputs), runtime: None, }
}

///|
fn Registry::load(
  self : Registry,
  source : @onnx.Model,
) -> @base.Session raise @mtc.InputError {
  let model = source.toposort()
  let graph = model.info()
  let last = Map([])
  for i, n in graph.nodes {
    for name in n.inputs {
      if !name.is_empty() {
        last[name] = i
      }
    }
  }
  for p in graph.outputs {
    last[p.name] = graph.nodes.length()
  }
  let steps = []
  for i, n in graph.nodes {
    guard self.domains.get(n.domain) is Some(table) &&
      table.get(n.op) is Some(kernel) else {
      raise @mtc.InvalidInput(
        "\{n.label()}: no reference implementation for \{n.domain}::\{n.op}",
      )
    }
    let release = []
    for name in n.inputs {
      if last.get(name) == Some(i) {
        release.push(name)
      }
    }
    for name in n.outputs {
      if !last.contains(name) {
        release.push(name)
      }
    }
    steps.push(Step::{ node: n, kernel, release, })
  }
  let weights = Map([])
  for t in model.weights() {
    weights[t.name] = t
  }
  let program : Program = { steps, weights, outputs: graph.outputs, }
  {
    inputs: model.input_metadata(),
    infer: values => program.infer(values),
    close: () => (),
  }
}

///|
/// Create a lazy CPU runner over a parsed ONNX model. Resolve external
/// weights before activating. Pass a registry to add custom implementations.
pub fn runner(
  model : @onnx.Model,
  name~ : String = "pluginref",
  references? : Registry,
) -> @base.Runner raise @mtc.InputError {
  let table = references.unwrap_or_else(() => registry())
  @base.Runner::new(name, () => table.load(model))
}

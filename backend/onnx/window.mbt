// SPDX-License-Identifier: Apache-2.0

///|
/// Extract a contiguous range of nodes. Values entering the range from
/// earlier nodes become graph inputs. Values consumed by later nodes become
/// outputs. Original initializer inputs and subgraph captures are preserved.
/// The end index is exclusive. Supply an annotated graph for internal cuts.
pub fn Model::window(
  self : Model,
  start : Int32,
  end : Int32,
  keep_inputs~ : Bool = false,
  keep_outputs~ : Bool = false,
) -> Model raise @mtc.InputError {
  let count = self.info.nodes.length()
  guard start >= 0 && end > start && end <= count else {
    raise @mtc.InvalidInput("invalid graph window [\{start}, \{end})")
  }
  if start == 0 && end == count {
    return self
  }
  let deps = self.dependencies()
  let reads = Map([])
  let outside = Map([])
  let consumed = Map([])
  for i, names in deps.reads {
    for name in names {
      consumed[name] = true
      if i < start || i >= end {
        outside[name] = true
      } else {
        reads[name] = true
      }
    }
  }
  for port in self.info.outputs {
    outside[port.name] = true
  }
  let inputs = Map([])
  let outputs = Map([])
  for port in self.info.inputs {
    if keep_inputs || reads.contains(port.name) {
      inputs[port.name] = true
    }
  }
  for i, node in self.info.nodes {
    for name in node.outputs {
      if name.is_empty() {
        continue
      }
      if i >= start && i < end {
        if !keep_outputs && (outside.contains(name) || !consumed.contains(name)) {
          outputs[name] = true
        }
      } else if reads.contains(name) {
        guard !keep_inputs else {
          raise @mtc.InvalidInput("window would change graph inputs")
        }
        inputs[name] = true
      }
    }
  }
  if keep_outputs {
    for port in self.info.outputs {
      let name = port.name
      outputs[name] = true
      if deps.producer.get(name) is Some(p) && start <= p && p < end {
        continue
      }
      if !deps.constants.contains(name) {
        inputs[name] = true
      }
    }
  }
  guard !outputs.is_empty() else {
    raise @mtc.InvalidInput("window has no observable tensors")
  }
  self.extract(inputs=inputs.keys().collect(), outputs=outputs.keys().collect())
}

// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from the responsibilities of Polygraphy FoldConstants. Isolate
// deterministic, input-independent regions and delegate only their numeric
// evaluation to an inference backend. Keep graph editing portable.

///|
fn initializer(tensor : @mtc.PackedTensor) -> Value {
  tensor_message(tensor).nested()
}

///|
fn Model::freeze(
  self : Model,
  replacements : Array[@mtc.PackedTensor],
) -> Model raise @mtc.InputError {
  if replacements.is_empty() {
    return self
  }
  let names = self.names()
  let renamed = Map([])
  let weights = self.graph.all(5)
  for item in replacements {
    renamed[item.name] = fresh_name(names, item.name + "__folded")
    weights.push(initializer(item))
  }
  let nodes = self.graph.all(1)
  for n in self.info.nodes {
    if n.outputs.any(x => renamed.contains(x)) {
      nodes[n.index] = renamed_node(nodes[n.index], 2, renamed)
    }
  }
  let updated = self.graph.replacing(1, nodes).replacing(5, weights)
  self.edit_graph(updated).extract()
}

///|
fn static_shapes(
  self : Model,
  limit : Int32,
) -> Array[@mtc.PackedTensor] raise @mtc.InputError {
  let result = []
  let known = self.types()
  let messages = self.graph.all(1)
  for node in self.info.nodes {
    guard node.domain.is_empty() &&
      node.op == "Shape" &&
      node.inputs is [input] &&
      node.outputs is [output] &&
      known.get(input) is Some(port) &&
      tensor_info(port.message()).shape is Some(dims) else {
      continue
    }
    let rank = dims.length().to_int64()
    let mut start = 0L
    let mut end = rank
    for attr in messages[node.index].message().messages(5) {
      match attr.text(1) {
        "start" => start = attr.number(3)
        "end" => end = attr.number(3)
        _ => ()
      }
    }
    if start < 0L {
      start += rank
    }
    if end < 0L {
      end += rank
    }
    start = start.clamp(min=0L, max=rank)
    end = end.clamp(min=start, max=rank)
    let n = (end - start).to_int()
    if n > limit / 8 {
      continue
    }
    let bytes = @buffer.Buffer(capacity=n * 8)
    for i in start.to_int()..<end.to_int() {
      guard dims[i] is Fixed(k) else { break }
      bytes.write_int64_le(k.to_int64())
    }
    if bytes.length() == n * 8 {
      result.push(
        @mtc.PackedTensor::new(bytes.to_bytes(), name=output, dtype=I64, shape=[
          n,
        ]),
      )
    }
  }
  result
}

///|
fn foldable(node : Node, fold_shapes : Bool) -> Bool {
  if !node.domain.is_empty() || (node.op == "Shape" && !fold_shapes) {
    return false
  }
  // Opt in pure standard operations. Random, control flow, training and
  // custom operators must remain live, even if they have no tensor inputs.
  match node.op {
    "Abs"
    | "Add"
    | "And"
    | "ArgMax"
    | "ArgMin"
    | "AveragePool"
    | "Cast"
    | "CastLike"
    | "Ceil"
    | "Clip"
    | "Concat"
    | "Constant"
    | "ConstantOfShape"
    | "Conv"
    | "Cos"
    | "CumSum"
    | "DequantizeLinear"
    | "Div"
    | "Equal"
    | "Erf"
    | "Exp"
    | "Expand"
    | "Flatten"
    | "Floor"
    | "Gather"
    | "GatherElements"
    | "GatherND"
    | "Gemm"
    | "Greater"
    | "GreaterOrEqual"
    | "Identity"
    | "IsInf"
    | "IsNaN"
    | "LeakyRelu"
    | "Less"
    | "LessOrEqual"
    | "Log"
    | "MatMul"
    | "Max"
    | "MaxPool"
    | "Mean"
    | "Min"
    | "Mod"
    | "Mul"
    | "Neg"
    | "NonZero"
    | "Not"
    | "OneHot"
    | "Or"
    | "Pad"
    | "Pow"
    | "QuantizeLinear"
    | "Range"
    | "Reciprocal"
    | "ReduceMax"
    | "ReduceMean"
    | "ReduceMin"
    | "ReduceProd"
    | "ReduceSum"
    | "Relu"
    | "Reshape"
    | "Resize"
    | "Round"
    | "Shape"
    | "Sigmoid"
    | "Sign"
    | "Sin"
    | "Size"
    | "Slice"
    | "Softmax"
    | "Split"
    | "Sqrt"
    | "Squeeze"
    | "Sub"
    | "Sum"
    | "Tanh"
    | "Tile"
    | "Transpose"
    | "Unsqueeze"
    | "Where"
    | "Xor" => true
    _ => false
  }
}

///|
fn Model::constant_outputs(
  self : Model,
  fold_shapes : Bool,
) -> Array[String] raise @mtc.InputError {
  let deps = self.dependencies()
  let known = deps.constants
  for input in self.info.inputs {
    // Overridable initializers are inputs, not compile-time constants.
    known.remove(input.name)
  }
  let computed = Map([])
  let demanded = Map([])
  for node in self.info.nodes {
    let reads = deps.reads[node.index]
    if foldable(node, fold_shapes) && reads.all(k => known.contains(k)) {
      for name in node.outputs {
        if !name.is_empty() {
          known[name] = true
          computed[name] = true
        }
      }
    } else {
      for name in reads {
        demanded[name] = true
      }
    }
  }
  for out in self.info.outputs {
    demanded[out.name] = true
  }
  computed.keys().filter(name => demanded.contains(name)).collect()
}

///|
/// Evaluate constant producers independently. Recursive also tries the
/// constant inputs of a failed producer. No mode suppresses a graph
/// extraction error or an invalid evaluator result.
pub(all) enum FoldPartitioning {
  Basic
  Recursive
}

///|
fn check_folded_outputs(
  names : Array[String],
  outputs : Array[@mtc.PackedTensor],
) -> Unit raise @mtc.InputError {
  guard outputs.length() == names.length() else {
    raise @mtc.InvalidInput(
      "constant evaluator returned the wrong number of outputs",
    )
  }
  for i, tensor in outputs {
    guard tensor.name == names[i] else {
      raise @mtc.InvalidInput(
        "constant evaluator returned unexpected output \{tensor.name}",
      )
    }
  }
}

///|
// All leaves in this work list were proven deterministic by constant_outputs.
// A failed leaf may expose more producers. Schedule each node once even if
// many leaves read it, and keep sibling outputs in the same evaluation.
fn Model::fold_partitions(
  self : Model,
  names : Array[String],
  mode : FoldPartitioning,
  evaluate : (Model) -> Array[@mtc.PackedTensor] raise @mtc.InputError,
  size_threshold : Int32,
  on_failure : ((ReadOnlyArray[String], String) -> Unit)?,
) -> Model raise @mtc.InputError {
  let deps = self.dependencies()
  let queued = FixedArray::make(self.info.nodes.length(), false)
  let work = []
  fn enqueue(name : String) -> Unit {
    if deps.producer.get(name) is Some(index) && !queued[index] {
      queued[index] = true
      work.push(index)
    }
  }

  for name in names {
    enqueue(name)
  }
  let replacements = []
  let mut cursor = 0
  while cursor < work.length() {
    let index = work[cursor]
    cursor += 1
    let node = self.info.nodes[index]
    let targets = node.outputs.iter().filter(name => !name.is_empty()).collect()
    let probe = self.extract_impl(inputs=[], outputs=targets, probe=true)
    let outputs = evaluate(probe) catch {
      @mtc.InvalidInput(reason) => {
        if on_failure is Some(report) {
          report(ReadOnlyArray::from_array(targets), reason)
        }
        if mode is Recursive {
          for name in deps.reads[index] {
            enqueue(name)
          }
        }
        continue
      }
    }
    check_folded_outputs(targets, outputs)
    for tensor in outputs {
      if tensor.data.length() <= size_threshold {
        replacements.push(tensor)
      }
    }
  }
  self.freeze(replacements)
}

///|
/// Replace input-independent values by initializers. Each probe has no
/// inputs. By default the evaluator runs once and any error propagates.
/// Set partitioning to keep successful regions and use on_failure to
/// observe evaluator errors. The size threshold limits retained bytes per
/// initializer. Evaluation itself can allocate larger working buffers.
pub fn Model::fold_constants(
  self : Model,
  evaluate : (Model) -> Array[@mtc.PackedTensor] raise @mtc.InputError,
  fold_shapes~ : Bool = true,
  size_threshold~ : Int32 = @int.MAX_VALUE,
  partitioning? : FoldPartitioning,
  on_failure? : (ReadOnlyArray[String], String) -> Unit,
) -> Model raise @mtc.InputError {
  guard size_threshold >= 0 && self.info.ir_version >= 4 else {
    raise @mtc.InvalidInput(
      "folding requires IR >= 4 and a non-negative size threshold",
    )
  }
  let mut model = self.toposort()
  if fold_shapes {
    model = model.freeze(static_shapes(model, size_threshold))
  }
  let names = model.constant_outputs(fold_shapes)
  if names.is_empty() {
    return model
  }
  if partitioning is Some(mode) {
    return model.fold_partitions(
      names, mode, evaluate, size_threshold, on_failure,
    )
  }
  let probe = model.extract_impl(inputs=[], outputs=names, probe=true)
  let outputs = evaluate(probe)
  check_folded_outputs(names, outputs)
  model.freeze(outputs.filter(t => t.data.length() <= size_threshold))
}

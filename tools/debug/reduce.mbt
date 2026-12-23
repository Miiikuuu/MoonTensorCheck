// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/debug/subtool/reduce.py. Search over graph
// windows, preserving all edges across a cut and rechecking final candidates.

///|
/// A failing graph and an optional nearby passing graph. A successful
/// reduction always reproduces the failure with a fresh final execution.
pub struct Reduction {
  failing : @onnx.Model
  passing : @onnx.Model?
  summary : Summary
}

///|
priv struct Search {
  session : Session
  graph : @onnx.Model
  keep_inputs : Bool
  keep_outputs : Bool
  successes : Map[Int32, (Int32, Int32)]
  mut start : Int32
  mut end : Int32
  mut current : @onnx.Model
}

///|
fn Search::cut(
  self : Search,
  start : Int32,
  end : Int32,
) -> @onnx.Model raise @mtc.InputError {
  self.graph.window(
    start,
    end,
    keep_inputs=self.keep_inputs,
    keep_outputs=self.keep_outputs,
  )
}

///|
async fn Search::probe(
  self : Search,
  phase : String,
  index : Int32,
  start : Int32,
  end : Int32,
) -> Bool {
  let model = self.cut(start, end)
  let count = model.info().nodes.length()
  let step = self.session.step(
    index,
    phase~,
    model=model.serialize(),
    num_nodes=count,
  )
  if step.success {
    if !self.successes.contains(count) {
      self.successes[count] = (start, end)
    }
  } else if count <= self.current.info().nodes.length() {
    self.current = model
    self.start = start
    self.end = end
  }
  step.success
}

///|
async fn Search::search(self : Search, phase : String, linear : Bool) -> Unit {
  let first = self.start
  let last = self.end
  let n = last - first
  let outputs = phase == "outputs"
  if linear {
    for index in 0..<n {
      let start = if outputs { first } else { first + index }
      let end = if outputs { last - index } else { last }
      let passed = self.probe(phase, index, start, end)
      guard index != 0 || !passed else {
        raise @mtc.InvalidInput(
          "the starting model passed the \{phase} check, failure not reproduced",
        )
      }
    }
    return
  }
  // Match the upstream BisectMarker's midpoint, rounding and replay indices.
  // Probe both endpoints explicitly where upstream assumes the verdict.
  let mut low = 0
  let mut high = n
  let mut pos = n / 2
  let mut index = 0
  while high - low > 1 {
    let start = if outputs { first } else { first + pos }
    let end = if outputs { first + pos + 1 } else { last }
    let passed = self.probe(phase, index, start, end)
    if passed == outputs {
      low = pos
    } else {
      high = pos
    }
    pos = low + (high - low + (if passed { 1 } else { 0 })) / 2
    index += 1
  }
  if outputs && low == 0 && n > 1 {
    ignore(self.probe("first_output", 0, first, first + 1))
  }
}

///|
fn Search::nearby(self : Search) -> @onnx.Model? raise @mtc.InputError {
  let n = self.current.info().nodes.length()
  let mut choice = None
  for count, _ in self.successes {
    if choice is Some(prev) {
      if prev < n && (count >= n || count <= prev) {
        continue
      }
      if prev >= n && count >= prev {
        continue
      }
    }
    choice = Some(count)
  }
  guard choice is Some(count) else { return None }
  let (start, end) = self.successes[count]
  Some(self.cut(start, end))
}

///|
/// Minimize a reproducible failure by first shortening graph outputs and
/// then moving inputs forward. Bisection assumes monotonic verdicts.
pub async fn Session::reduce(
  self : Session,
  graph : @onnx.Model,
  linear~ : Bool = false,
  keep_inputs~ : Bool = false,
  keep_outputs~ : Bool = false,
  find_good~ : Bool = false,
) -> Reduction {
  guard self.candidate is Some(_) && (!keep_inputs || !keep_outputs) else {
    raise @mtc.InvalidInput(
      "reduction needs a candidate path and a movable input or output boundary",
    )
  }
  let end = graph.info().nodes.length()
  guard end > 0 else {
    raise @mtc.InvalidInput("cannot reduce a graph with no nodes")
  }
  let search : Search = {
    session: self,
    graph,
    keep_inputs,
    keep_outputs,
    successes: Map([]),
    start: 0,
    end,
    current: graph,
  }
  if !linear {
    let initial = self.step(
      0,
      phase="verify_start",
      model=graph.serialize(),
      num_nodes=end,
      force=true,
    )
    guard !initial.success else {
      raise @mtc.InvalidInput(
        "the starting model passed, failure not reproduced",
      )
    }
  }
  if !keep_outputs {
    search.search("outputs", linear)
  }
  if !keep_inputs {
    search.search("inputs", linear)
  }
  let failing = search.current
  let passing = if find_good { search.nearby() } else { None }
  let confirmed = self.step(
    0,
    phase="verify_bad",
    model=failing.serialize(),
    num_nodes=failing.info().nodes.length(),
    force=true,
  )
  guard !confirmed.success else {
    raise @mtc.InvalidInput("final model did not reproduce the failure")
  }
  if passing is Some(model) {
    let good = self.step(
      0,
      phase="verify_good",
      model=model.serialize(),
      num_nodes=model.info().nodes.length(),
      force=true,
    )
    guard good.success else {
      raise @mtc.InvalidInput("the passing candidate failed revalidation")
    }
  }
  { failing, passing, summary: self.summary(), }
}

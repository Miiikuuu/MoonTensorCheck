// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy Comparator.run. Run one model at a time with a
// reusable cache, or keep a group of sessions active for streaming.

///|
/// A set of runners active together for one-sample-at-a-time evaluation.
/// Always close the group after use. Previously active runners are borrowed.
struct RunnerGroup {
  runners : Array[Runner]
  owned : Array[Runner]
  mut closed : Bool
  mut iteration : Int32
}

///|
/// Load all runners. Roll back earlier activations on failure.
pub fn activate_all(
  runners : ArrayView[Runner],
) -> RunnerGroup raise @mtc.InputError {
  guard !runners.is_empty() else {
    raise @mtc.InvalidInput("no runners selected")
  }
  let group : RunnerGroup = {
    runners: runners.to_owned(),
    owned: [],
    closed: false,
    iteration: 0,
  }
  for runner in group.runners {
    if !runner.is_active() {
      runner.activate() catch {
        @mtc.InvalidInput(msg) => {
          group.close()
          raise @mtc.InvalidInput("could not activate group: \{msg}")
        }
      }
      group.owned.push(runner)
    }
  }
  group
}

///|
/// Release sessions opened by this group in reverse activation order.
pub fn RunnerGroup::close(self : RunnerGroup) -> Unit {
  if !self.closed {
    self.closed = true
    for i = self.owned.length() - 1; i >= 0; i = i - 1 {
      self.owned[i].deactivate()
    }
  }
}

///|
/// Evaluate one shared feed. The result is directly consumable by an
/// accuracy or validation stream. Failing groups release owned sessions.
pub fn RunnerGroup::step(
  self : RunnerGroup,
  inputs : @mtc.Tensors,
) -> @mtc.RunResults raise @mtc.InputError {
  guard !self.closed else { raise @mtc.InvalidInput("runner group is closed") }
  let results = []
  for runner in self.runners {
    let output = runner.infer(inputs) catch {
      @mtc.InvalidInput(msg) => {
        self.close()
        raise @mtc.InvalidInput("iteration \{self.iteration}: \{msg}")
      }
    }
    results.push(@mtc.RunnerResults::{
      name: runner.name,
      iterations: [output],
    })
  }
  self.iteration += 1
  @mtc.from_runs(results)
}

///|
/// Process the entire input cache on one runner at a time. Warm-up uses
/// sample zero and does not contribute outputs or timings to the run.
pub fn run(
  runners : ArrayView[Runner],
  inputs : @mtc.DataLoaderCache,
  warm_up~ : Int32 = 0,
) -> @mtc.RunResults raise @mtc.InputError {
  guard !runners.is_empty() && warm_up >= 0 else {
    raise @mtc.InvalidInput("expected runners and non-negative warm-up count")
  }
  let results = []
  for runner in runners {
    let row = runner.with_session(active => {
      for _ in 0..<warm_up {
        ignore(active.infer(inputs.sample(0)))
      }
      let iterations = ReadOnlyArray::makei(inputs.length(), i => {
        active.infer(inputs.sample(i)) catch {
          @mtc.InvalidInput(msg) =>
            raise @mtc.InvalidInput("iteration \{i}: \{msg}")
        }
      })
      @mtc.RunnerResults::{ name: active.name, iterations, }
    })
    results.push(row)
  }
  @mtc.from_runs(results)
}

// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's Comparator.run(use_subprocess=True). Send the
// original options to the same executable. Only the chosen runner is built.
// Samples travel through a private directory, never through the shell.

///|
fn worker_outputs(workspace : String, index : Int32) -> String {
  "\{workspace}/runner-\{index}"
}

///|
fn RunCapture::needs_feeds(self : RunCapture) -> Bool {
  self.inputs is Some(_) || self.blobs is Some(_)
}

///|
// This internal entry point never dispatches another inference worker.
// Use the original plan indices for provider, runner name and graph edits.
async fn run_one_worker(
  raw_index : String,
  workspace : String,
  args : ArrayView[String],
) -> Int32 {
  let index = @string.parse_int(raw_index)
  let options = parse_inference(args)
  defer options.compare.close()
  guard options.isolated && index >= 0 && index < options.plan.selected.length() else {
    raise @mtc.InvalidInput("invalid isolated runner request")
  }
  let outputs = worker_outputs(workspace, index)
  let inputs = "\{workspace}/inputs"
  let save_feeds = index == 0 &&
    (options.plan.selected.length() > 1 || options.capture.needs_feeds())
  @fs.mkdir(outputs)
  if save_feeds {
    @fs.mkdir(inputs)
  }
  let paths = if index == 0 { options.load_inputs } else { [inputs] }
  let runners = options.plan.build(
    options.generation,
    options.load_inputs,
    only=index,
  )
  let group = @base.activate_all(runners)
  defer group.close()
  let feeds = FeedSource::open(options, runners[0], paths)
  defer feeds.inputs.close()
  for i = 0; ; i = i + 1 {
    let (feed, more) = feeds.next(i)
    if i == 0 {
      for _ in 0..<options.warm_up {
        ignore(runners[0].infer(feed))
      }
    }
    let runs = group.step(feed)
    // Keep native numeric samples, including nonfinite values and runtime.
    // No postprocessing or scoring is done in the worker.
    if save_feeds {
      save_data(iteration_path(inputs, i), Outputs(feed), false)
    }
    save_data(iteration_path(outputs, i), Runs(runs), false)
    if !more {
      break
    }
  }
  0
}

///|
async fn infer_isolated(
  options : InferenceOptions,
  evaluator : Evaluator,
  args : ArrayView[String],
) -> Unit {
  let workspace = @fs.tmpdir(prefix="mtc-run")
  defer @fs.remove(workspace, recursive=true, allow_missing=true)
  let paths = []
  for i, spec in options.plan.selected {
    let label = "runner \{i} (\{spec.kind.prefix()})"
    async fn execute() -> @process.ProcessResult {
      @process.run(
        @env.args()[0],
        ["__run-one", i.to_string(), workspace, ..args],
        extra_env={ "_MTC_ISOLATED_RUNNER": "1" },
        stdin=Empty,
        stdout=Discard,
        stderr=Inherit,
        cancel_handler=@process.hard_cancel(),
      )
    }
    let worker = match options.subprocess_timeout {
      None => execute()
      Some(seconds) =>
        @async.with_timeout(
          seconds * 1000,
          execute,
          error=@mtc.InvalidInput("\{label} timed out after \{seconds}s"),
        )
    }
    guard worker.exit_code == 0 else {
      raise @mtc.InvalidInput("\{label} exited with code \{worker.exit_code}")
    }
    paths.push(worker_outputs(workspace, i))
  }
  // With no requested captures, reuse the aligned readers directly. The
  // parent then retains only the active sample and accumulated diagnostics.
  if !(evaluator is Unchecked(_)) &&
    !options.capture.needs_feeds() &&
    options.capture.outputs is None {
    compare_saved(
      { ..options, load_outputs: [..paths, ..options.load_outputs], },
      evaluator,
    )
    return
  }
  // Preserve cached-mode document boundaries, including one complete
  // JSON document for a single unchecked runner. Only live results are saved.
  let runs = load_results(paths)
  let combined = load_results(options.load_outputs, live=runs)
  if options.capture.needs_feeds() {
    options.capture.save_feeds(load_inputs(["\{workspace}/inputs"]))
  }
  if options.capture.outputs is Some(path) {
    options.capture.save_dataset(path, Runs(runs))
  }
  ignore(evaluator.consume(combined, options.compare.json, false))
}

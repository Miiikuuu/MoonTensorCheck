// SPDX-License-Identifier: Apache-2.0

///|
priv enum Evaluator {
  Unchecked(Postprocess?)
  Validation(@mtc.RunStream[@mtc.RunValidation])
  Evaluation(@mtc.RunStream[@mtc.RunEvaluation])
  Accuracy(@mtc.RunStream[@mtc.AccuracyResults])
}

///|
fn InferenceOptions::evaluator(
  self : InferenceOptions,
) -> Evaluator raise @mtc.InputError {
  if self.mode.checks is ValidateAndCompare {
    Evaluation(new_evaluation_stream(self.compare, self.mode))
  } else if self.mode.checks is ValidateOnly {
    Validation(new_validation_stream(self.compare, self.mode))
  } else if self.plan.selected.length() > 1 || !self.load_outputs.is_empty() {
    Accuracy(new_accuracy_stream(self.compare, self.mode))
  } else {
    Unchecked(self.mode.postprocess)
  }
}

///|
fn Evaluator::consume(
  self : Evaluator,
  runs : @mtc.RunResults,
  json : Bool,
  more : Bool,
) -> Bool raise @mtc.InputError {
  match self {
    Accuracy(stream) => stream.push(runs, more~)
    Evaluation(stream) => stream.push(runs, more~)
    Validation(stream) => stream.push(runs, more~)
    Unchecked(postprocess) => {
      let runs = match postprocess {
        None => runs
        Some(config) => @mtc.postprocess(runs, outputs => config.apply(outputs))
      }
      if json {
        println(@json.to_json(runs).stringify())
      } else {
        for runner in runs.runners {
          let name = @json.to_json(runner.name).stringify()
          println("runner \{name} iterations=\{runner.iterations.length()}")
          for row in runner.iterations {
            let runtime = row.runtime.unwrap_or(0.0) * 1000.0
            println("  runtime_ms=\{runtime}")
            for t in row.outputs.tensors() {
              println(
                "  \{@json.to_json(t.name).stringify()} \{t.dtype}\{@json.to_json(t.shape).stringify()}",
              )
            }
          }
        }
      }
      true
    }
  }
}

///|
async fn Evaluator::finish(
  self : Evaluator,
  options : InferenceOptions,
) -> Int32 {
  match self {
    Unchecked(_) => 0
    Validation(stream) => finish_validation(options.compare, stream.finish())
    Evaluation(stream) =>
      finish_evaluation(options.compare, options.mode, stream.finish())
    Accuracy(stream) =>
      finish_accuracy(options.compare, options.mode, stream.finish())
  }
}

///|
fn run_generated(
  options : InferenceOptions,
  runners : Array[@base.Runner],
) -> (@mtc.DataLoaderCache, @mtc.RunResults) raise @mtc.InputError {
  // Sample generation needs the first model's metadata. Reuse its session
  // for the first inference and release it before opening the next model.
  let (cache, first) = runners[0].with_session(r => {
    let loader = options.generation.loader(r.input_metadata())
    let cache = @mtc.input_cache(loader.inputs())
    (cache, @base.run([r], cache, warm_up=options.warm_up))
  })
  if runners.length() == 1 {
    return (cache, first)
  }
  let rest = @base.run(runners[1:], cache, warm_up=options.warm_up)
  (cache, @mtc.join_runs([first, rest]))
}

///|
async fn infer_cached(
  options : InferenceOptions,
  evaluator : Evaluator,
) -> Unit {
  let runners = options.plan.build(options.generation, options.load_inputs)
  let (cache, runs) = if options.load_inputs.is_empty() {
    run_generated(options, runners)
  } else {
    let cache = load_inputs(options.load_inputs)
    (cache, @base.run(runners, cache, warm_up=options.warm_up))
  }
  let combined = append_saved_outputs(runs, options.load_outputs)
  options.capture.save_cached(cache, runs)
  ignore(evaluator.consume(combined, options.compare.json, false))
}

///|
async fn infer_streaming(
  options : InferenceOptions,
  evaluator : Evaluator,
) -> Unit {
  let runners = options.plan.build(options.generation, options.load_inputs)
  let group = @base.activate_all(runners)
  defer group.close()
  let generated = if options.load_inputs.is_empty() {
    Some(options.generation.loader(runners[0].input_metadata()))
  } else {
    None
  }
  let inputs = input_replay(options.load_inputs)
  defer inputs.close()
  let saved : Array[Replay[@mtc.RunResults]] = []
  defer (for reader in saved {
    reader.close()
  })
  for path in options.load_outputs {
    saved.push(output_replay(path))
  }
  options.capture.open_stream()
  let mut index = 0
  while true {
    let (feed, more) = match generated {
      Some(loader) => (loader.sample(index), index + 1 < loader.length())
      None => {
        let next = inputs.next()
        (next, inputs.more())
      }
    }
    let runs = group.step(feed)
    let (combined, _) = aligned_outputs(saved, index, live=(runs, more))
    options.capture.save_sample(index, feed, runs)
    let proceed = evaluator.consume(combined, options.compare.json, more)
    if !proceed {
      inputs.validate_tail()
      for reader in saved {
        reader.validate_tail()
      }
      break
    }
    if !more {
      break
    }
    index += 1
  }
}

///|
// Reading only saved columns needs neither an input loader nor a model.
// Use the same per-sample checks and early-exit behavior as live streaming.
async fn compare_saved(
  options : InferenceOptions,
  evaluator : Evaluator,
) -> Unit {
  let readers : Array[Replay[@mtc.RunResults]] = []
  defer (for reader in readers {
    reader.close()
  })
  for path in options.load_outputs {
    readers.push(output_replay(path))
  }
  let mut index = 0
  while true {
    let (batch, more) = aligned_outputs(readers, index)
    if !evaluator.consume(batch, options.compare.json, more) {
      for reader in readers {
        reader.validate_tail()
      }
      break
    }
    if !more {
      break
    }
    index += 1
  }
}

///|
async fn run_models(args : ArrayView[String]) -> Int32 {
  if args.is_empty() || args.contains("-h") || args.contains("--help") {
    println(model_usage)
    return 0
  }
  let (argv, script) = run_script_args(args)
  let options = parse_inference(argv, script?)
  defer options.compare.close()
  if script is Some(target) {
    let source = @template.run_script(argv)
    if target == "-" {
      @stdio.stdout.text.write(source)
    } else {
      @fs.write_text(target, source, create_mode=CreateNew)
    }
    return 0
  }
  let evaluator = options.evaluator()
  if options.plan.selected.is_empty() {
    compare_saved(options, evaluator)
  } else if options.streaming {
    infer_streaming(options, evaluator)
  } else {
    infer_cached(options, evaluator)
  }
  evaluator.finish(options)
}

// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/plugin/subtool/autotune.py. Keep the
// exact validated graph and reject numerically incorrect candidates.

///|
async fn TuneArgs::optimize(
  self : TuneArgs,
  source : @onnx.Model,
  available : Array[@plugin.Replacement],
  scripts : Map[String, String],
  cache : Bytes?,
) -> (@onnx.Model, Json, Bytes?) {
  let feeds = self.samples(source)
  let workspace = @fs.tmpdir(prefix="mtc-tuning")
  defer @fs.remove(workspace, recursive=true, allow_missing=true)
  let context : TrialContext = { args: self, feeds, workspace, timing: cache, }
  let baseline = self.measure(context.runner(source), feeds, None)
  let search = @plugin.search(
    available,
    baseline_ms=baseline.latency_ms,
    mode=self.mode,
    max_combinations=self.budget,
    threshold=self.threshold,
  )
  let mut best = source
  let trials : Array[Json] = []
  while search.next() is Some(selected) {
    let names = @json.to_json(selected.map(p => p.name))
    let boundaries = @json.to_json(
      selected.map(p => p.instances.map(i => i.outputs)),
    )
    let outcome = try {
      let model = apply_plugins(source, selected, scripts)
      let timing = self.measure(context.runner(model), feeds, Some(baseline))
      Ok((model, timing.latency_ms))
    } catch {
      @mtc.InvalidInput(reason) => Err(reason)
      other => raise other
    }
    match outcome {
      Ok((candidate, elapsed)) => {
        let faster = search.record(Some(elapsed))
        if faster {
          best = candidate
        }
        trials.push({
          "plugins": names,
          "outputs": boundaries,
          "passed": true,
          "latency_ms": @json.to_json(elapsed),
        })
      }
      Err(reason) => {
        ignore(search.record(None))
        trials.push({
          "plugins": names,
          "outputs": boundaries,
          "passed": false,
          "error": @json.to_json(reason),
        })
      }
    }
  }
  let report : Json = {
    "backend": if self.cpu {
      "onnxrt"
    } else {
      "trt"
    },
    "mode": @json.to_json(self.mode),
    "skipped": false,
    "samples": @json.to_json(feeds.length()),
    "warm_up": @json.to_json(self.warm),
    "repeats": @json.to_json(self.repeats),
    "atol": @json.to_json(self.atol),
    "rtol": @json.to_json(self.rtol),
    "baseline_ms": @json.to_json(baseline.latency_ms),
    "best_ms": @json.to_json(search.best_ms()),
    "performance_improvement": @json.to_json(search.improvement() * 100.0),
    "num_combinations_tested": @json.to_json(search.count()),
    "selected": @json.to_json(search.selected().map(p => p.name)),
    "selected_config": @json.to_json(search.selected()),
    "trials": Json::array(trials),
  }
  (best, report, context.timing)
}

///|
async fn tune_plugins(argv : ArrayView[String]) -> Int32 {
  let (files, rest) = graph_files(argv)
  let args = parse_tuning(rest)
  let options = args.options
  let target = if args.skip {
    None
  } else {
    Some(
      options.output.unwrap_or_else(() => options.relative("optimized.onnx")),
    )
  }
  let existing = if args.cache is Some(path) && @fs.exists(path) {
    Some(@fs.read_binary(path))
  } else {
    None
  }
  let save_cache = if existing is None { args.cache } else { None }
  let destinations = Map([])
  for item in [target, args.save, args.report, save_cache] {
    if item is Some(path) {
      let key = @path.Path(path).resolve().to_string()
      guard !destinations.contains(key) && !@fs.exists(path) else {
        raise @mtc.InvalidInput(
          "existing or conflicting tuning output: \{path}",
        )
      }
      destinations[key] = true
    }
  }
  let source = load_graph(options.source, directory?=files.directory)
  let (catalog, available) = if options.config is Some(path) {
    let items = read_plugin_config(path).filter(p => options.accept(p.name))
    (options.catalog(selected=items.map(p => p.name)), items)
  } else {
    let catalog = options.catalog()
    (catalog, catalog.matches(source))
  }
  let created : Array[String] = []
  errdefer (for file in created {
    @fs.remove(file, allow_missing=true)
  })
  let counts = Map([])
  for p in available {
    counts[p.name] = p.instances.length()
  }
  let report : Json = if target is Some(file) {
    let (best, summary, timing) = args.optimize(
      source,
      available,
      catalog.scripts,
      existing,
    )
    if save_cache is Some(path) {
      guard timing is Some(data) else {
        raise @mtc.InvalidInput("TensorRT did not return a timing cache")
      }
      @fs.write_binary(path, data, create_mode=CreateNew)
      created.push(path)
    }
    files.save(file, best, created~)
    summary
  } else {
    { "skipped": true }
  }
  if args.save is Some(path) {
    @fs.write_text(
      path,
      @plugin.encode_config(available, json=path.to_lower().has_suffix(".json")),
      create_mode=CreateNew,
    )
    created.push(path)
  }
  if report is Object(info) {
    info["matches"] = @json.to_json(counts)
    if target is Some(file) {
      info["output"] = @json.to_json(file)
    }
    if args.save is Some(path) {
      info["config"] = @json.to_json(path)
    }
  }
  if args.report is Some(path) {
    @fs.write_text(
      path,
      report.stringify(indent=2) + "\n",
      create_mode=CreateNew,
    )
    created.push(path)
  }
  println(
    if options.json {
      report.stringify()
    } else {
      report.stringify(indent=2)
    },
  )
  0
}

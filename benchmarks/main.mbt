// SPDX-License-Identifier: Apache-2.0

///|
// Use exact binary fractions so the Python and MoonBit inputs agree bit for
// bit. Reduce i before multiplying to avoid overflow on large tensors.
fn values(n : Int32, candidate : Bool) -> @mtc.Tensors raise @mtc.InputError {
  let data = ReadOnlyArray::makei(n, i => {
    let x = 1.0 + (i % 65521 * 1877 % 65521).to_double() / 65536.0
    if candidate {
      x + (i % 65519 * 887 % 65519 - 32759).to_double() / 4294967296.0
    } else {
      x
    }
  })
  @mtc.from_tensors([{ name: "x", dtype: "float64", shape: [n], data, }])
}

///|
async fn load_tensor(path : String) -> @mtc.Tensors {
  if path.has_suffix(".npy") {
    @mtc.load_npy(@fs.read_binary(path), name="x")
  } else if path.has_suffix(".npz") {
    @mtc.load_npz(@fs.read_binary(path))
  } else {
    @mtc.parse(@fs.read_text(path))
  }
}

///|
// Separate function so that each iteration releases both parsed documents.
async fn compare_files(reference : String, actual : String) -> @mtc.Report {
  let a = load_tensor(reference)
  let b = load_tensor(actual)
  @mtc.compare(a, b)
}

///|
#derive(ToJson)
priv struct Measurement {
  samples_ms : Array[Double]
  passed : Bool
  abs_diff : Double
  rel_diff : Double
}

///|
#derive(ToJson)
priv struct ScoreMeasurement {
  samples_ms : Array[Double]
  passed : Bool
  score : Double
}

///|
fn run_metric(
  a : @mtc.Tensors,
  b : @mtc.Tensors,
  metric : String,
  repeats : Int32,
) -> Unit raise {
  let samples_ms = []
  for i in 0..<=repeats {
    let t = @bench.monotonic_clock_start()
    let result = @mtc.compare_metric(a, b, metric~)
    let elapsed = @bench.monotonic_clock_end(t)
    if i > 0 {
      samples_ms.push(elapsed / 1000.0)
    }
    if i == repeats {
      let summary : ScoreMeasurement = {
        samples_ms,
        passed: result.passed,
        score: result.checks[0].metric.unwrap().value,
      }
      println(@json.to_json(summary).stringify())
    }
  }
}

///|
#derive(ToJson)
priv struct IndexMeasurement {
  samples_ms : Array[Double]
  indices : ReadOnlyArray[Double]
}

///|
fn run_top_k(a : @mtc.Tensors, repeats : Int32) -> Unit raise {
  let samples_ms = []
  for i in 0..<=repeats {
    let t = @bench.monotonic_clock_start()
    let result = @mtc.top_k(a, k=10)
    let elapsed = @bench.monotonic_clock_end(t)
    if i > 0 {
      samples_ms.push(elapsed / 1000.0)
    }
    if i == repeats {
      let summary : IndexMeasurement = {
        samples_ms,
        indices: result.get("x").unwrap().data,
      }
      println(@json.to_json(summary).stringify())
    }
  }
}

///|
fn run_accuracy(
  a : @mtc.Tensors,
  b : @mtc.Tensors,
  repeats : Int32,
) -> Unit raise {
  let baseline : @mtc.IterationResult = { outputs: a, runtime: None, }
  let candidate : @mtc.IterationResult = { outputs: b, runtime: None, }
  let runs = @mtc.from_runs([
    { name: "reference", iterations: [baseline, baseline, baseline], },
    { name: "actual", iterations: [candidate, baseline, candidate], },
  ])
  let samples_ms = []
  for i in 0..<=repeats {
    let t = @bench.monotonic_clock_start()
    let result = @mtc.compare_accuracy(
      runs,
      compare_func=(x, y) => @mtc.compare_metric(x, y, metric="l2"),
      check_average=true,
    )
    let elapsed = @bench.monotonic_clock_end(t)
    if i > 0 {
      samples_ms.push(elapsed / 1000.0)
    }
    if i == repeats {
      let pair = result.pairs[0]
      guard pair.total == 3 && pair.iterations[1].passed else {
        fail("unexpected run result")
      }
      let summary : ScoreMeasurement = {
        samples_ms,
        passed: result.passed,
        score: pair.averages.unwrap()[0].metric.unwrap().value,
      }
      println(@json.to_json(summary).stringify())
    }
  }
}

///|
#derive(ToJson)
priv struct InputMeasurement {
  samples_ms : Array[Double]
  values : Array[Double]
}

///|
fn run_inputs(n : Int32, repeats : Int32) -> Unit raise {
  let metadata = @mtc.metadata([@mtc.spec("x", "float64", [Fixed(n)])])
  let loader = @mtc.data_loader(metadata)
  let samples_ms = []
  for i in 0..<=repeats {
    let start = @bench.monotonic_clock_start()
    let feed = loader.sample(0)
    let elapsed = @bench.monotonic_clock_end(start)
    if i > 0 {
      samples_ms.push(elapsed / 1000.0)
    }
    if i == repeats {
      let x = feed.get("x").unwrap().data
      let values = Array::makei(16, k => x[n / 16 * k])
      values.push(x[n - 1])
      println(
        @json.to_json(InputMeasurement::{ samples_ms, values, }).stringify(),
      )
    }
  }
}

///|
fn run_validation(n : Int32, repeats : Int32) -> Unit raise {
  let data = values(n, false)
  let runs = @mtc.from_runs([
    { name: "reference", iterations: [{ outputs: data, runtime: None, }], },
  ])
  let samples_ms = []
  for i in 0..<=repeats {
    let t = @bench.monotonic_clock_start()
    let report = @mtc.validate_runs(runs, check_inf=true)
    let elapsed = @bench.monotonic_clock_end(t)
    let check = report.checks[0].report.checks[0]
    guard report.passed && check.count == n && check.invalid == 0 else {
      fail("unexpected validation result")
    }
    if i > 0 {
      samples_ms.push(elapsed / 1000.0)
    }
  }
  let result : Json = {
    "samples_ms": @json.to_json(samples_ms),
    "passed": true,
  }
  println(result.stringify())
}

///|
async fn run(args : ArrayView[String]) -> Unit {
  guard args.length() >= 3 && args.length() <= 5 else {
    fail("expected SIZE REPEATS MODE [RUN | REFERENCE ACTUAL]")
  }
  let n = @string.parse_int(args[0])
  let repeats = @string.parse_int(args[1])
  let mode = args[2]
  if mode == "layout-manual" && args.length() == 3 {
    return run_layout(n, repeats)
  }
  if mode == "layout" && args.length() == 3 {
    let matching = @mtc.matching(names=Polygraphy, check_shapes=false)
    return run_layout(n, repeats, compare=(a, b) => {
      @mtc.compare(a, b, matching~, atol=0, rtol=0)
    })
  }
  if mode == "cuda" && args.length() <= 4 {
    guard n >= 1 && n <= 16 * 1024 * 1024 && repeats > 0 && repeats <= 100_000 else {
      fail("expected 1 to 16777216 CUDA bytes and 1 to 100000 repeats")
    }
    let pinned_limit = if args.length() == 4 {
      Some(@string.parse_int(args[3]))
    } else {
      None
    }
    return measure_transfers(n, repeats, pinned_limit?)
  }
  if mode == "lpips" &&
    args.length() == 4 &&
    n >= 31 &&
    n <= 4096 &&
    repeats > 0 {
    return measure_lpips(args[3], n, repeats)
  }
  if mode is ("extract" | "prune" | "bounds") &&
    args.length() == 5 &&
    n > 0 &&
    repeats > 0 {
    return run_graph(args[3], args[4], mode, repeats)
  }
  if mode == "trt-python" &&
    args.length() == 5 &&
    args[4] == "--allow-python" &&
    n > 0 &&
    repeats > 0 {
    return measure_runner(mode, args[3], n, repeats)
  }
  if mode
    is ("onnxrt" | "trt" | "rtx" | "pluginref" | "tf" | "pyt" | "pyt-cuda") &&
    args.length() == 4 &&
    n > 0 &&
    repeats > 0 {
    return measure_runner(mode, args[3], n, repeats)
  }
  guard n > 0 && repeats > 0 && (args.length() == 3 || mode == "elemwise") else {
    fail("expected positive sizes and repeats, file benchmarks use elemwise")
  }
  if mode == "generate" {
    return run_inputs(n, repeats)
  }
  if mode == "validate" {
    return run_validation(n, repeats)
  }
  let inputs = if args.length() == 3 {
    Some((values(n, false), values(n, true)))
  } else {
    None
  }
  if mode == "topk" && inputs is Some((a, _)) {
    return run_top_k(a, repeats)
  }
  if mode == "runs" && inputs is Some((a, b)) {
    return run_accuracy(a, b, repeats)
  }
  if mode is ("l2" | "cosine" | "psnr" | "snr") && inputs is Some((a, b)) {
    return run_metric(a, b, mode, repeats)
  }
  let samples_ms = []
  for i in 0..<=repeats {
    let t = @bench.monotonic_clock_start()
    let report = match inputs {
      None if args.length() == 4 => {
        let runs = @mtc.parse_runs_bytes(@fs.read_binary(args[3]))
        @mtc.compare(
          runs.runners[0].iterations[0].outputs,
          runs.runners[1].iterations[0].outputs,
        )
      }
      None => compare_files(args[3], args[4])
      Some((a, b)) =>
        match mode {
          "elemwise" => @mtc.compare(a, b)
          "strict" => @mtc.compare(a, b, atol=0, rtol=0)
          _ => @mtc.compare_stat(a, b, check_error_stat=mode)
        }
    }
    let elapsed = @bench.monotonic_clock_end(t)
    let stats = report.checks[0].stats.unwrap()
    guard stats.count == n && report.passed == (mode != "strict") else {
      fail("unexpected benchmark verdict or input length")
    }
    if i > 0 {
      samples_ms.push(elapsed / 1000.0)
    }
    if i == repeats {
      let (abs_diff, rel_diff) = match stats.decision {
        Some(d) => (d.abs_diff, d.rel_diff)
        None => (stats.max_abs_diff.unwrap(), stats.max_rel_diff.unwrap())
      }
      let summary : Measurement = {
        samples_ms,
        passed: report.passed,
        abs_diff,
        rel_diff,
      }
      println(@json.to_json(summary).stringify())
    }
  }
}

///|
async fn main {
  run(@env.args()[1:]) catch {
    err => {
      println("Benchmark failed: \{err}")
      @env.exit(2)
    }
  }
}

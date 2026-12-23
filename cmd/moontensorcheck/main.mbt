///|
let usage =
  #|Usage: moontensorcheck REFERENCE.json ACTUAL.json [options]
  #|  --atol N      Absolute tolerance (default 1e-5)
  #|  --rtol N      Relative tolerance (default 1e-5)
  #|  --equal-inf   Accept infinities with the same sign
  #|  --json        Write the full report as JSON
  #|  -h, --help    Show this message
  #|Exit codes: 0 pass, 1 comparison failed, 2 invalid arguments or input.

///|
async fn load(path : String) -> @mtc.Tensors {
  @mtc.parse(@fs.read_text(path)) catch {
    @mtc.InvalidInput(reason) => raise @mtc.InvalidInput("\{path}: \{reason}")
    e => raise @mtc.InvalidInput("\{path}: \{e}")
  }
}

///|
fn describe(info : @mtc.TensorInfo?) -> String {
  match info {
    None => "absent"
    Some(t) => "\{t.dtype}\{@json.to_json(t.shape).stringify()}"
  }
}

///|
fn show_report(report : @mtc.Report) -> Unit {
  for c in report.checks {
    let name = @json.to_json(c.name).stringify()
    println(
      "\{c.status} \{name}  \{describe(c.reference)} -> \{describe(c.actual)}",
    )
    if c.stats is Some(s) {
      let max_error = s.max_abs_diff.map(x => x.to_string()).unwrap_or("n/a")
      let index = s.max_abs_index
        .map(x => @json.to_json(x).stringify())
        .unwrap_or("n/a")
      println(
        "  mismatches=\{s.mismatches}/\{s.count} ratio=\{s.mismatch_ratio} max_abs=\{max_error} at \{index} NaN=\{s.nan_pairs} Inf=\{s.inf_pairs}",
      )
      for sample in s.samples {
        println(
          "  \{@json.to_json(sample.index).stringify()} reference=\{sample.reference} actual=\{sample.actual} abs=\{sample.abs_diff} rel=\{sample.rel_diff}",
        )
      }
    }
  }
  if report.first_failure is Some(name) {
    println("FAIL first_failure=\{@json.to_json(name).stringify()}")
  } else {
    println("PASS")
  }
}

///|
async fn run(args : Array[String]) -> Int32 {
  let paths = []
  let mut atol = None
  let mut rtol = None
  let mut equal_inf = false
  let mut json = false
  for i = 1; i < args.length(); i = i + 1 {
    let arg = args[i]
    match arg {
      "--help" | "-h" => {
        println(usage)
        return 0
      }
      "--atol" | "--rtol" => {
        guard i + 1 < args.length() else {
          raise @mtc.InvalidInput("\{arg} needs a number")
        }
        let value = @string.parse_double(args[i + 1]) catch {
          _ =>
            raise @mtc.InvalidInput("invalid number for \{arg}: \{args[i+1]}")
        }
        guard value.is_finite() && value >= 0 else {
          raise @mtc.InvalidInput("\{arg} must be finite and non-negative")
        }
        if arg == "--atol" {
          atol = Some(value)
        } else {
          rtol = Some(value)
        }
        continue i + 2
      }
      "--equal-inf" => equal_inf = true
      "--json" => json = true
      _ if arg.has_prefix("-") =>
        raise @mtc.InvalidInput("unknown option: \{arg}")
      _ => paths.push(arg)
    }
  }
  guard paths.length() == 2 else { raise @mtc.InvalidInput(usage) }
  let reference = load(paths[0])
  let actual = load(paths[1])
  let report = @mtc.compare(reference, actual, atol?, rtol?, equal_inf~)
  if json {
    println(@json.to_json(report).stringify())
  } else {
    show_report(report)
  }
  if report.passed {
    0
  } else {
    1
  }
}

///|
async fn main {
  let code = run(@env.args()) catch {
    @mtc.InvalidInput(reason) => {
      @stdio.stderr.text.write("error: \{reason}\n")
      2
    }
    e => {
      @stdio.stderr.text.write("error: \{e}\n")
      2
    }
  }
  @env.exit(code)
}

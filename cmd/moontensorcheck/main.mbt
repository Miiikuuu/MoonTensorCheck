// SPDX-License-Identifier: Apache-2.0

///|
async fn load(path : String) -> @mtc.Tensors {
  @mtc.parse(@fs.read_text(path)) catch {
    @mtc.InvalidInput(reason) => raise @mtc.InvalidInput("\{path}: \{reason}")
    e => raise @mtc.InvalidInput("\{path}: \{e}")
  }
}

///|
async fn run(args : ArrayView[String]) -> Int32 {
  guard parse_args(args) is Some(options) else {
    println(usage)
    return 0
  }
  let reference = load(options.reference)
  let actual = load(options.actual)
  let report = @mtc.compare(
    reference,
    actual,
    atol?=options.atol,
    rtol?=options.rtol,
    equal_inf=options.equal_inf,
  )
  if options.json {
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
  let code = run(@env.args()[1:]) catch {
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

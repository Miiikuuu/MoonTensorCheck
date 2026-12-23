// SPDX-License-Identifier: Apache-2.0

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
        "  mismatches=\{s.mismatches}/\{s.count} ratio=\{s.mismatch_ratio}" +
        " max_abs=\{max_error} at \{index} NaN=\{s.nan_pairs} Inf=\{s.inf_pairs}",
      )
      for sample in s.samples {
        println(
          "  \{@json.to_json(sample.index).stringify()} reference=\{sample.reference} actual=\{sample.actual}" +
          " abs=\{sample.abs_diff} rel=\{sample.rel_diff}",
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

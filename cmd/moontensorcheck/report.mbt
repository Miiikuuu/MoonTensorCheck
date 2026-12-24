// SPDX-License-Identifier: Apache-2.0

///|
fn describe(info : @mtc.TensorInfo?) -> String {
  match info {
    None => "absent"
    Some(t) => "\{t.dtype}\{@json.to_json(t.shape).stringify()}"
  }
}

///|
fn show_comparison(report : @mtc.Comparison) -> Unit {
  show_checks(report)
  show_result(report.first_failure)
}

///|
fn show_checks(report : @mtc.Comparison) -> Unit {
  for c in report.checks {
    let name = @json.to_json(c.name).stringify()
    if c.reference is None && c.actual is None {
      println("\{c.status} \{name}")
    } else {
      println(
        "\{c.status} \{name}  \{describe(c.reference)} -> \{describe(c.actual)}",
      )
    }
    if c.alignment is Some(a) {
      let target = @json.to_json(a.actual_name).stringify()
      let axes = if a.permutation is Some(order) {
        " axes=" + @json.to_json(order).stringify()
      } else {
        ""
      }
      println(
        "  actual=\{target} matched_by=\{a.matched_by} shape=\{a.shape_action}\{axes}",
      )
    }
    if c.atol is Some(a) && c.rtol is Some(r) {
      println("  atol=\{a} rtol=\{r}")
    }
    if c.metric is Some(m) {
      let bound = if m.metric == "l2" || m.metric == "lpips" {
        "maximum"
      } else {
        "minimum"
      }
      println("  \{m.metric}=\{m.value} \{bound}=\{m.threshold}")
    }
    if c.indices is Some(r) {
      println(
        "  index_tolerance=\{r.index_tolerance} mismatches=\{r.mismatches}/\{r.checked}",
      )
      for s in r.samples {
        let rank = s.observed_rank.map(i => i.to_string()).unwrap_or("absent")
        println(
          "  \{@json.to_json(s.index).stringify()} reference=\{s.reference} actual=\{s.actual} observed_rank=\{rank}",
        )
      }
    }
    if c.decision() is Some(d) {
      let q = d.error_quantile.map(x => " q=\{x}").unwrap_or("")
      println(
        "  decision=\{d.check_error_stat}\{q} abs=\{d.abs_diff} rel=\{d.rel_diff}",
      )
    }
    if c.stats is Some(s) {
      if s.decision is Some(_) {
        println("  Elementwise diagnostics:")
      }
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
}

///|
fn show_validation(report : @mtc.ValidationReport) -> Unit {
  show_validation_checks(report)
  show_result(report.first_failure)
}

///|
fn show_validation_checks(report : @mtc.ValidationReport) -> Unit {
  for check in report.checks {
    let name = @json.to_json(check.name).stringify()
    println(
      "\{name} invalid=\{check.invalid}/\{check.count} NaN=\{check.nan_count} Inf=\{check.inf_count}",
    )
    for sample in check.samples {
      println(
        "  \{@json.to_json(sample.index).stringify()} value=\{sample.value}",
      )
    }
  }
}

///|
fn show_result(first_failure : String?) -> Unit {
  if first_failure is Some(name) {
    println("FAIL first_failure=\{@json.to_json(name).stringify()}")
  } else {
    println("PASS")
  }
}

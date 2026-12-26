// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's comparator argument groups. One ordered set of
// criteria applies to replay, live inference and offline re-evaluation.

///|
priv struct Criteria {
  names : Array[String]
  bounds : Map[String, MetricBounds]
}

///|
priv struct MetricBounds {
  mut fallback : Double?
  named : Map[String, Double]
}

///|
fn Criteria::new() -> Criteria {
  { names: [], bounds: Map([]), }
}

///|
fn threshold_target(flag : String) -> String? {
  match flag {
    "--l2-threshold" => Some("l2")
    "--cosine-similarity-threshold" => Some("cosine_similarity")
    "--psnr-threshold" => Some("psnr")
    "--snr-threshold" => Some("snr")
    "--lpips-threshold" => Some("perceptual_metrics")
    _ => None
  }
}

///|
fn metric_name(name : String) -> String {
  match name {
    "cosine_similarity" => "cosine"
    "perceptual_metrics" => "lpips"
    _ => name
  }
}

///|
// Both parsers must consume exactly the same number of arguments. A
// negative threshold is a value, even when it starts with a minus sign.
fn comparison_group_end(
  args : ArrayView[String],
  i : Int32,
) -> Int32 raise @mtc.InputError {
  let flag = args[i]
  guard is_postprocess(flag) ||
    flag is ("--compare" | "--compare-func") ||
    threshold_target(flag) is Some(_) else {
    return i
  }
  let mut end = i + 1
  while end < args.length() && !args[end].has_prefix("--") && args[end] != "-h" {
    end += 1
  }
  guard end > i + 1 else {
    raise @mtc.InvalidInput("\{flag} needs at least one value")
  }
  end
}

///|
fn Criteria::add(self : Criteria, name : String) -> Unit raise @mtc.InputError {
  let expanded = match name {
    "distance_metrics" => ["l2", "cosine_similarity"]
    "quality_metrics" => ["psnr", "snr"]
    "simple"
    | "indices"
    | "l2"
    | "cosine_similarity"
    | "psnr"
    | "snr"
    | "perceptual_metrics" => [name]
    _ => raise @mtc.InvalidInput("unknown comparison function: \{name}")
  }
  for target in expanded {
    if !self.names.contains(target) {
      self.names.push(target)
    }
  }
}

///|
fn MetricBounds::add(
  self : MetricBounds,
  target : String,
  flag : String,
  token : String,
) -> Unit raise @mtc.InputError {
  let (output, raw) = match token.rev_split_once(":") {
    Some((name, value)) => {
      guard !name.is_blank() else {
        raise @mtc.InvalidInput("empty output name for \{flag}")
      }
      (Some(name.to_owned()), value.to_owned())
    }
    None => (None, token)
  }
  let bound = @string.parse_double(raw) catch {
    _ => raise @mtc.InvalidInput("invalid threshold for \{flag}: \{token}")
  }
  @mtc.check_metric_bound(metric_name(target), bound)
  match output {
    Some(name) => {
      guard !self.named.contains(name) else {
        raise @mtc.InvalidInput("duplicate \{flag} for \{name}")
      }
      self.named[name] = bound
    }
    None => {
      guard self.fallback is None else {
        raise @mtc.InvalidInput("duplicate default for \{flag}")
      }
      self.fallback = Some(bound)
    }
  }
}

///|
fn Criteria::consume(
  self : Criteria,
  flag : String,
  values : ArrayView[String],
) -> Unit raise @mtc.InputError {
  match threshold_target(flag) {
    Some(target) => {
      let bounds = self.bounds.get_or_init(target, () => {
        fallback: None,
        named: Map([]),
      })
      for value in values {
        bounds.add(target, flag, value)
      }
    }
    None =>
      for value in values {
        self.add(value)
      }
  }
}

///|
fn Criteria::check(
  self : Criteria,
  comparing~ : Bool,
  recheck~ : Bool,
  has_metric~ : Bool,
  has_simple~ : Bool,
  has_ranking~ : Bool,
  average~ : Bool,
  fail_fast~ : Bool,
  stat~ : String?,
  stat_by_name~ : Map[String, String],
) -> Unit raise @mtc.InputError {
  for name, _ in self.bounds {
    guard self.names.contains(name) else {
      raise @mtc.InvalidInput(
        "metric-specific thresholds require --compare \{name}",
      )
    }
  }
  if self.names.is_empty() {
    return
  }
  guard comparing else {
    raise @mtc.InvalidInput("--compare requires --runs, run or check accuracy")
  }
  guard !has_metric else {
    raise @mtc.InvalidInput(
      "use metric-specific thresholds with --compare instead of --metric or --threshold",
    )
  }
  let simple = self.names.contains("simple")
  guard simple || !has_simple else {
    raise @mtc.InvalidInput(
      "error statistics and tolerances require --compare simple",
    )
  }
  let indices = self.names.contains("indices")
  guard indices || !has_ranking else {
    raise @mtc.InvalidInput("ranking options require --compare indices")
  }
  guard !indices || !recheck else {
    raise @mtc.InvalidInput("saved index verdicts cannot be re-evaluated")
  }
  if average {
    guard !fail_fast && !indices else {
      raise @mtc.InvalidInput(
        "--check-average cannot be combined with indices or --fail-fast",
      )
    }
    // Named scalar modes can cover every output. When names are supplied,
    // averaging checks coverage after resolving them against the tensors.
    let elementwise_default = stat is Some("elemwise") ||
      (!recheck && stat is None)
    if simple &&
      (
        (elementwise_default && stat_by_name.is_empty()) ||
        stat_by_name.values().any(s => s == "elemwise")
      ) {
      raise @mtc.InvalidInput(
        "--check-average needs a scalar --check-error-stat for simple",
      )
    }
  }
}

///|
// All criteria share output matching. Restrict ranking and the LPIPS
// session to their own callbacks so they cannot mask another criterion.
fn Options::for_criterion(self : Options, name : String) -> Options {
  let bounds = self.criteria.bounds.get_or_default(name, {
    fallback: None,
    named: Map([]),
  })
  {
    ..self,
    metric: if name is ("simple" | "indices") {
      None
    } else {
      Some(metric_name(name))
    },
    ranking: if name == "indices" {
      self.ranking
    } else {
      None
    },
    perceptual: if name == "perceptual_metrics" {
      self.perceptual
    } else {
      None
    },
    threshold: bounds.fallback,
    threshold_by_name: bounds.named,
  }
}

///|
fn Options::functions(self : Options) -> Array[@mtc.CompareFunc] {
  if self.criteria.names.is_empty() {
    return [
      { name: "default", evaluate: (a, b) => self.compare_outputs(a, b), },
    ]
  }
  self.criteria.names.map(name => {
    let options = self.for_criterion(name)
    @mtc.CompareFunc::{
      name,
      evaluate: (a, b) => options.compare_outputs(a, b),
    }
  })
}

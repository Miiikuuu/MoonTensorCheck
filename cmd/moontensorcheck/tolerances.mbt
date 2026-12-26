// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's comparison argument groups. Keep a single
// grammar for standalone files, run options and saved accuracy checks.

///|
priv struct PerOutput[T] {
  mut fallback : T?
  named : Map[String, T]
}

///|
fn[T] PerOutput::new() -> PerOutput[T] {
  { fallback: None, named: Map([]), }
}

///|
fn[T] PerOutput::is_empty(self : PerOutput[T]) -> Bool {
  self.fallback is None && self.named.is_empty()
}

///|
fn[T] PerOutput::add(
  self : PerOutput[T],
  flag : String,
  output : String?,
  value : T,
) -> Unit raise @mtc.InputError {
  match output {
    Some(name) => {
      guard !name.is_blank() && !self.named.contains(name) else {
        raise @mtc.InvalidInput(
          "empty or duplicate output for \{flag}: \{name}",
        )
      }
      self.named[name] = value
    }
    None => {
      guard self.fallback is None else {
        raise @mtc.InvalidInput("duplicate default for \{flag}")
      }
      self.fallback = Some(value)
    }
  }
}

///|
priv enum OutputOption {
  Absolute
  Relative
  Statistic
  Quantile
  Displacement
  Threshold
  Metric(String)
}

///|
fn output_option(flag : String) -> OutputOption? {
  match flag {
    "--atol" | "--abs-tol" | "--atol-for" => Some(Absolute)
    "--rtol" | "--rel-tol" | "--rtol-for" => Some(Relative)
    "--check-error-stat" | "--check-error-stat-for" => Some(Statistic)
    "--error-quantile" | "--error-quantile-for" => Some(Quantile)
    "--index-tolerance" | "--index-tolerance-for" => Some(Displacement)
    "--threshold" | "--threshold-for" => Some(Threshold)
    "--l2-threshold" | "--l2-tolerance" => Some(Metric("l2"))
    "--cosine-similarity-threshold" => Some(Metric("cosine_similarity"))
    "--psnr-threshold" | "--psnr-tolerance" => Some(Metric("psnr"))
    "--snr-threshold" | "--snr-tolerance" => Some(Metric("snr"))
    "--lpips-threshold" | "--lpips-tolerance" =>
      Some(Metric("perceptual_metrics"))
    _ => None
  }
}

///|
fn is_statistic(value : String) -> Bool {
  value is ("elemwise" | "max" | "mean" | "median" | "quantile")
}

///|
// A named override can precede the default. Only take further bare
// tokens when they are values, to retain e.g. --atol 1e-3 ref.npy out.npy.
fn OutputOption::end(
  self : OutputOption,
  args : ArrayView[String],
  i : Int32,
) -> Int32 raise @mtc.InputError {
  let flag = args[i]
  if flag.has_suffix("-for") {
    guard i + 2 < args.length() else {
      raise @mtc.InvalidInput("\{flag} needs NAME VALUE")
    }
    return i + 3
  }
  let mut end = i + 1
  while end < args.length() && !args[end].has_prefix("--") && args[end] != "-h" {
    let token = args[end]
    if end > i + 1 {
      let raw = match token.rev_split_once(":") {
        Some((_, value)) => value.to_owned()
        None => token
      }
      if self is Statistic {
        if !is_statistic(raw) {
          break
        }
      } else {
        ignore(@string.parse_double(raw)) catch {
          _ => break
        }
      }
    }
    end += 1
  }
  guard end > i + 1 else {
    raise @mtc.InvalidInput("\{flag} needs at least one value")
  }
  end
}

///|
priv struct Tolerances {
  atol : PerOutput[Double]
  rtol : PerOutput[Double]
  stat : PerOutput[String]
  quantile : PerOutput[Double]
  index : PerOutput[Int32]
  threshold : PerOutput[Double]
}

///|
fn Tolerances::new() -> Tolerances {
  {
    atol: PerOutput::new(),
    rtol: PerOutput::new(),
    stat: PerOutput::new(),
    quantile: PerOutput::new(),
    index: PerOutput::new(),
    threshold: PerOutput::new(),
  }
}

///|
fn Tolerances::consume(
  self : Tolerances,
  criteria : Criteria,
  option : OutputOption,
  flag : String,
  values : ArrayView[String],
) -> Unit raise @mtc.InputError {
  if flag.has_suffix("-for") {
    self.add(criteria, option, flag, Some(values[0]), values[1])
    return
  }
  for token in values {
    // TensorFlow names can contain port numbers such as "scores:0".
    let (output, raw) = match token.rev_split_once(":") {
      Some((name, value)) => (Some(name.to_owned()), value.to_owned())
      None => (None, token)
    }
    self.add(criteria, option, flag, output, raw)
  }
}

///|
fn Tolerances::add(
  self : Tolerances,
  criteria : Criteria,
  option : OutputOption,
  flag : String,
  output : String?,
  raw : String,
) -> Unit raise @mtc.InputError {
  match option {
    Statistic => {
      guard is_statistic(raw) else {
        raise @mtc.InvalidInput("unknown error statistic: \{raw}")
      }
      self.stat.add(flag, output, raw)
    }
    Displacement => {
      let value = @string.parse_int(raw) catch {
        _ => raise @mtc.InvalidInput("invalid integer for \{flag}: \{raw}")
      }
      guard value >= 0 else {
        raise @mtc.InvalidInput("\{flag} must be non-negative")
      }
      self.index.add(flag, output, value)
    }
    Metric(target) => {
      let value = numeric_tolerance(flag, raw)
      @mtc.check_metric_bound(metric_name(target), value)
      let bounds = criteria.bounds.get_or_init(target, PerOutput::new)
      bounds.add(flag, output, value)
    }
    Threshold => self.threshold.add(flag, output, numeric_tolerance(flag, raw))
    Absolute | Relative | Quantile => {
      let value = numeric_tolerance(flag, raw)
      guard value >= 0 && (!(option is Quantile) || value <= 1) else {
        raise @mtc.InvalidInput("out of range for \{flag}: \{raw}")
      }
      let bounds = match option {
        Absolute => self.atol
        Relative => self.rtol
        _ => self.quantile
      }
      bounds.add(flag, output, value)
    }
  }
}

///|
fn numeric_tolerance(
  flag : String,
  raw : String,
) -> Double raise @mtc.InputError {
  let value = @string.parse_double(raw) catch {
    _ => raise @mtc.InvalidInput("invalid number for \{flag}: \{raw}")
  }
  guard value.is_finite() else {
    raise @mtc.InvalidInput("\{flag} must be finite")
  }
  value
}

// SPDX-License-Identifier: Apache-2.0

///|
fn Tensors::require_name(
  self : Tensors,
  name : String,
  field : String,
) -> Unit raise InputError {
  guard self.entries.contains(name) else {
    raise InvalidInput("\{field}: unknown reference tensor \{name}")
  }
}

///|
fn check_overrides(
  reference : Tensors,
  overrides : Map[String, Double],
  field : String,
) -> Unit raise InputError {
  for name, value in overrides {
    reference.require_name(name, field)
    guard value.is_finite() && value >= 0 else {
      raise InvalidInput("\{field} for \{name} must be finite and non-negative")
    }
  }
}

///|
/// Resolve all options before reading values. An invalid configuration must
/// still fail if the candidate has a missing or differently shaped output.
fn resolve_modes(
  reference : Tensors,
  default_stat : String,
  default_quantile : Double?,
  stats : Map[String, String],
  quantiles : Map[String, Double],
) -> (Mode, Map[String, Mode]) raise InputError {
  let q = default_quantile.unwrap_or(0.99)
  guard q >= 0 && q <= 1 else {
    raise InvalidInput("error_quantile must be in [0, 1]")
  }
  let fallback = Mode::parse(default_stat, q)
  let modes : Map[String, Mode] = Map([])
  let mut has_quantile = fallback is Quantile(_)
  for name, stat in stats {
    reference.require_name(name, "check_error_stat")
    let mode = Mode::parse(stat, q) catch {
      InvalidInput(message) => raise InvalidInput("\{name}: \{message}")
    }
    if mode is Quantile(_) {
      has_quantile = true
    }
    modes[name] = mode
  }
  guard default_quantile is None || has_quantile else {
    raise InvalidInput("error_quantile requires check_error_stat=quantile")
  }
  for name, value in quantiles {
    reference.require_name(name, "error_quantile")
    guard modes.get(name).unwrap_or(fallback) is Quantile(_) else {
      raise InvalidInput(
        "error_quantile for \{name} requires check_error_stat=quantile",
      )
    }
    guard value >= 0 && value <= 1 else {
      raise InvalidInput("error_quantile for \{name} must be in [0, 1]")
    }
    modes[name] = Quantile(value)
  }
  (fallback, modes)
}

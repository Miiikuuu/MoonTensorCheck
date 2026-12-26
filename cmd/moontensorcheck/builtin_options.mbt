// SPDX-License-Identifier: Apache-2.0

///|
// Keep the built-in comparison stage separate from pair selection and
// validation. A custom comparator replaces this entire group in any order.
priv struct BuiltinOptions {
  mut selected : Bool
  criteria : Criteria
  limits : Tolerances
  mut indices : Bool
  mut top_k : Int32?
  mut axis : Int32?
  mut metric : String?
  mut lpips_model : String?
  mut equal_inf : Bool
  aliases : Map[String, String]
  mut name_matching : String?
  mut check_shapes : Bool
}

///|
fn BuiltinOptions::new() -> BuiltinOptions {
  {
    selected: false,
    criteria: Criteria::new(),
    limits: Tolerances::new(),
    indices: false,
    top_k: None,
    axis: None,
    metric: None,
    lpips_model: None,
    equal_inf: false,
    aliases: Map([]),
    name_matching: None,
    check_shapes: true,
  }
}

///|
fn BuiltinOptions::consume(
  self : BuiltinOptions,
  args : ArrayView[String],
  i : Int32,
  next : Int32,
) -> Int32 raise @mtc.InputError {
  self.selected = true
  let flag = args[i]
  if next != i {
    let values = args[i + 1:next]
    if output_option(flag) is Some(option) {
      self.limits.consume(self.criteria, option, flag, values)
    } else {
      for value in values {
        self.criteria.add(value)
      }
    }
    return next
  }
  match flag {
    "--indices" => self.indices = true
    "--top-k" => {
      self.top_k = Some(integer_option(args, i, self.top_k))
      return i + 2
    }
    "--axis" => {
      self.axis = Some(integer_option(args, i, self.axis))
      return i + 2
    }
    "--lpips-model" => {
      guard self.lpips_model is None &&
        i + 1 < args.length() &&
        !args[i + 1].has_prefix("-") else {
        raise @mtc.InvalidInput("expected one --lpips-model FILE")
      }
      self.lpips_model = Some(args[i + 1])
      return i + 2
    }
    "--metric" => {
      guard self.metric is None && i + 1 < args.length() else {
        raise @mtc.InvalidInput("expected one --metric MODE")
      }
      self.metric = Some(args[i + 1])
      return i + 2
    }
    "--equal-inf" | "--infinities-compare-equal" => self.equal_inf = true
    "--match-output" => {
      guard i + 2 < args.length() &&
        !args[i + 1].has_prefix("-") &&
        !args[i + 2].has_prefix("-") &&
        !args[i + 1].is_blank() &&
        !args[i + 2].is_blank() &&
        !self.aliases.contains(args[i + 1]) else {
        raise @mtc.InvalidInput(
          "--match-output expects a unique reference and an actual name",
        )
      }
      self.aliases[args[i + 1]] = args[i + 2]
      return i + 3
    }
    "--match-outputs" => {
      guard self.name_matching is None &&
        i + 1 < args.length() &&
        args[i + 1] is ("exact" | "polygraphy") else {
        raise @mtc.InvalidInput("--match-outputs expects exact or polygraphy")
      }
      self.name_matching = Some(args[i + 1])
      return i + 2
    }
    "--no-shape-check" => self.check_shapes = false
    _ => raise @mtc.InvalidInput("unknown option: \{flag}")
  }
  i + 1
}

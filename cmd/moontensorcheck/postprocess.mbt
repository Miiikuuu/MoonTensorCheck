// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's ComparatorPostprocessArgs and TopKPostprocessFunc.
// Apply named Top-K rules to raw outputs before any comparison callback.

///|
priv struct Postprocess {
  mut fallback : (Int32, Int32)?
  counts : Map[String, Int32]
  axes : Map[String, Int32]
}

///|
fn Postprocess::new() -> Postprocess {
  { fallback: None, counts: Map([]), axes: Map([]), }
}

///|
fn is_postprocess(flag : String) -> Bool {
  flag is ("--postprocess" | "--postprocess-func")
}

///|
fn Postprocess::add(
  self : Postprocess,
  token : String,
) -> Unit raise @mtc.InputError {
  let (target, spec) = match token.rev_split_once(":") {
    Some((name, rule)) => {
      guard !name.is_blank() else {
        raise @mtc.InvalidInput("empty --postprocess output name")
      }
      (Some(name.to_owned()), rule)
    }
    None => (None, token[:])
  }
  let invalid = "expected [NAME:]top-K[,axis=N] for --postprocess: \{token}"
  guard spec.strip_prefix("top-") is Some(params) else {
    raise @mtc.InvalidInput(invalid)
  }
  let (raw, axis) = match params.split_once(",") {
    Some((count, extra)) => {
      guard extra.strip_prefix("axis=") is Some(value) else {
        raise @mtc.InvalidInput(invalid)
      }
      let axis = @string.parse_int(value) catch {
        _ => raise @mtc.InvalidInput(invalid)
      }
      (count, axis)
    }
    None => (params, -1)
  }
  let k = @string.parse_int(raw) catch { _ => raise @mtc.InvalidInput(invalid) }
  guard k >= 0 && (k > 0 || !params.contains(",")) else {
    raise @mtc.InvalidInput(
      "Top-K requires nonnegative K and a positive K with axis",
    )
  }
  match target {
    None => {
      guard self.fallback is None else {
        raise @mtc.InvalidInput("duplicate default --postprocess rule")
      }
      self.fallback = Some((k, axis))
    }
    Some(name) => {
      guard !self.counts.contains(name) else {
        raise @mtc.InvalidInput("duplicate --postprocess rule for \{name}")
      }
      self.counts[name] = k
      // A named rule without an axis always targets the last dimension,
      // including when the global default has an explicit axis.
      if k > 0 {
        self.axes[name] = axis
      }
    }
  }
}

///|
fn Postprocess::apply(
  self : Postprocess,
  tensors : @mtc.Tensors,
) -> @mtc.Tensors raise @mtc.InputError {
  let (k, axis) = self.fallback.unwrap_or((0, -1))
  @mtc.top_k(tensors, k~, axis~, k_by_name=self.counts, axis_by_name=self.axes)
}

///|
fn[T] RunOptions::prepare(
  self : RunOptions,
  stream : @mtc.RunStream[T],
) -> @mtc.RunStream[T] {
  if self.scripts.postprocess is Some(_) {
    return stream.with_iteration_postprocess((name, row) => {
      self.scripts.open().postprocess(name, row)
    })
  }
  guard self.postprocess is Some(config) else { return stream }
  stream.with_postprocess(outputs => config.apply(outputs))
}

///|
fn RunOptions::transform(
  self : RunOptions,
  runs : @mtc.RunResults,
) -> @mtc.RunResults raise @mtc.InputError {
  if self.scripts.postprocess is Some(_) {
    return @mtc.postprocess_iterations(runs, (name, row) => {
      self.scripts.open().postprocess(name, row)
    })
  }
  guard self.postprocess is Some(config) else { return runs }
  @mtc.postprocess(runs, outputs => config.apply(outputs))
}

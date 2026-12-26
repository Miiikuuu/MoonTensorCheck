// SPDX-License-Identifier: Apache-2.0

///|
/// Summary of one tensor. Statistics and histogram bins cover finite
/// values only. A preview appears only when requested.
#derive(ToJson)
pub struct TensorSummary {
  name : String
  shape : ReadOnlyArray[Int32]
  dtype : String
  count : Int32
  finite : Int32
  nan_count : Int32
  positive_inf : Int32
  negative_inf : Int32
  minimum : Double?
  maximum : Double?
  mean : Double?
  histogram : Array[Int32]?
  values : Array[Double]?
}

///|
/// Tensor summaries at one position in an input or runner sequence.
#derive(ToJson)
pub struct IterationSummary {
  iteration : Int32
  runner_index : Int32?
  runner : String?
  runtime : Double?
  tensors : Array[TensorSummary]
}

///|
/// A dataset description with a possibly truncated list of iterations.
#derive(ToJson)
pub struct DataSummary {
  kind : String
  runner_count : Int32
  iteration_count : Int32
  samples : Array[IterationSummary]
}

///|
/// Inspect the first iteration of each runner or all iterations. Optional
/// ten-bin histograms use the finite range. num_items=-1 shows every value.
pub fn inspect_data(
  dataset : Dataset,
  all~ : Bool = false,
  histogram~ : Bool = false,
  num_items? : Int32,
) -> DataSummary raise @comparator.InputError {
  check_preview(num_items)
  let samples = []
  let kind = match dataset {
    Outputs(_) => "tensors"
    Inputs(_) => "inputs"
    Runs(_) => "runs"
  }
  let runs = dataset.as_runs("inputs")
  let has_runners = dataset is Runs(_)
  for i, runner in runs.runners {
    for j, it in runner.iterations {
      let tensors = it.outputs
        .tensors()
        .map(t => summarize(t, histogram, num_items))
      samples.push(IterationSummary::{
        iteration: j,
        runner_index: if has_runners {
          Some(i)
        } else {
          None
        },
        runner: if has_runners {
          Some(runner.name)
        } else {
          None
        },
        runtime: it.runtime,
        tensors,
      })
      if !all {
        break
      }
    }
  }
  {
    kind,
    runner_count: if has_runners {
      runs.runners.length()
    } else {
      0
    },
    iteration_count: runs.iteration_count(),
    samples,
  }
}

///|
fn check_preview(num_items : Int32?) -> Unit raise @comparator.InputError {
  if num_items is Some(limit) && limit < -1 {
    raise @comparator.InvalidInput("num_items must be non-negative or -1")
  }
}

///|
/// Summarize aligned batches while retaining only the requested previews.
/// Results use the same runner-major order as inspect_data, even when a
/// runner's samples arrive in several files.
pub fn inspection_stream(
  all~ : Bool = false,
  histogram~ : Bool = false,
  num_items? : Int32,
) -> @comparator.RunStream[DataSummary] raise @comparator.InputError {
  check_preview(num_items)
  let groups : Array[Array[IterationSummary]] = []
  let mut count = 0
  @comparator.new_stream(
    (batch, start, _) => {
      count = start + batch.iteration_count()
      if all || start == 0 {
        for i, runner in batch.runners {
          if start == 0 {
            groups.push([])
          }
          for j, it in runner.iterations {
            groups[i].push({
              iteration: start + j,
              runner_index: Some(i),
              runner: Some(runner.name),
              runtime: it.runtime,
              tensors: it.outputs
              .tensors()
              .map(t => summarize(t, histogram, num_items)),
            })
            if !all {
              break
            }
          }
        }
      }
      true
    },
    () => {
      let samples = []
      for group in groups {
        samples.append(group)
      }
      {
        kind: "runs",
        runner_count: groups.length(),
        iteration_count: count,
        samples,
      }
    },
  )
}

///|
fn summarize(
  t : @comparator.Tensor,
  histogram : Bool,
  num_items : Int32?,
) -> TensorSummary {
  let mut nan_count = 0
  let mut positive_inf = 0
  let mut negative_inf = 0
  let mut finite = 0
  let mut lo = 0.0
  let mut hi = 0.0
  for x in t.data {
    if x.is_nan() {
      nan_count += 1
    } else if x.is_inf() {
      if x < 0 {
        negative_inf += 1
      } else {
        positive_inf += 1
      }
    } else {
      if finite == 0 || x < lo {
        lo = x
      }
      if finite == 0 || x > hi {
        hi = x
      }
      finite += 1
    }
  }
  let bins = if histogram { Array::make(10, 0) } else { [] }
  // Scale extreme ranges before subtraction to avoid overflow.
  let factor = if (hi - lo).is_inf() { 0.5 } else { 1.0 }
  let width = hi * factor - lo * factor
  let magnitude = if lo.abs() > hi.abs() { lo.abs() } else { hi.abs() }
  let mut mean = None
  if finite > 0 {
    let mut total = 0.0
    let mut correction = 0.0
    let scale = if magnitude > 0.0 { magnitude } else { 1.0 }
    for x in t.data {
      if !x.is_finite() {
        continue
      }
      let normalized = x / scale
      let next = total + normalized
      correction += if total.abs() >= normalized.abs() {
        total - next + normalized
      } else {
        normalized - next + total
      }
      total = next
      if histogram {
        let index = if width == 0 {
          5
        } else {
          ((x * factor - lo * factor) / width * 10).to_int()
        }
        bins[if index >= 10 { 9 } else { index }] += 1
      }
    }
    mean = Some((total + correction) / finite.to_double() * scale)
  }
  let count = t.data.length()
  let values = num_items.map(n => {
    let limit = if n < 0 || n > count { count } else { n }
    Array::makei(limit, i => t.data[i])
  })
  {
    name: t.name,
    shape: t.shape,
    dtype: t.dtype,
    count,
    finite,
    nan_count,
    positive_inf,
    negative_inf,
    minimum: if finite > 0 {
      Some(lo)
    } else {
      None
    },
    maximum: if finite > 0 {
      Some(hi)
    } else {
      None
    },
    mean,
    histogram: if histogram {
      Some(bins)
    } else {
      None
    },
    values,
  }
}

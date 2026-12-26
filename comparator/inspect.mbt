// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's inspect data and AccuracyResult.stats. Inspection
// keeps original bounds, including outcomes that cannot be re-thresholded.

///|
/// A saved output. A bare verdict has neither metrics nor error statistics.
#derive(ToJson)
pub struct ScoreSummary {
  name : String
  passed : Bool
  metric : MetricDecision?
  summary : ErrorSummary?
}

///|
/// Scores from a single sample in the order in which they were recorded.
#derive(ToJson)
pub struct ScoreIteration {
  iteration : Int32
  passed : Bool
  outputs : Array[ScoreSummary]
}

///|
/// Counts cover the complete pair. The iteration list may show only its
/// first sample. Averages are present only for the average aggregation.
#derive(ToJson)
pub struct PairSummary {
  reference_index : Int32
  actual_index : Int32
  reference : String
  actual : String
  passed : Bool
  matched : Int32
  mismatched : Int32
  total : Int32
  iterations : Array[ScoreIteration]
  averages : Array[Average]?
}

///|
/// Decisions from one saved criterion under its existing thresholds.
#derive(ToJson)
pub struct AccuracySummary {
  aggregation : String
  passed : Bool
  pairs : Array[PairSummary]
}

///|
fn SavedScore::inspect(self : SavedScore, name : String) -> ScoreSummary {
  match self {
    Verdict(passed) => { name, passed, metric: None, summary: None, }
    Scalar(metric, value, threshold) => {
      let passed = metric_passed(metric, value, threshold)
      {
        name,
        passed,
        metric: Some({ metric, value, threshold, passed, }),
        summary: None,
      }
    }
    Errors(s) => {
      let passed = s.decision().map(d => d.passed).unwrap_or(s.passed)
      { name, passed, metric: None, summary: Some({ ..s, passed, }), }
    }
  }
}

///|
fn SavedPair::inspect(
  self : SavedPair,
  average : Bool,
  all : Bool,
) -> PairSummary raise InputError {
  let iterations = []
  let totals = Map([])
  let mut matched = 0
  for i, row in self.iterations {
    let keep = all || i == 0
    let outputs = []
    let mut passed = true
    for name, score in row {
      let output = score.inspect(name)
      if !output.passed {
        passed = false
      }
      if average {
        let summary = output.summary
        add_to_average(
          totals,
          name,
          name,
          output.metric,
          summary.bind(s => s.decision()),
          summary.map(s => s.atol),
          summary.map(s => s.rtol),
        )
      }
      if keep {
        outputs.push(output)
      }
    }
    if passed {
      matched += 1
    }
    if keep {
      iterations.push(ScoreIteration::{ iteration: i, passed, outputs, })
    }
  }
  let total = self.iterations.length()
  let averages = if average { Some(finish_averages(totals)) } else { None }
  let passed = match averages {
    Some(scores) => scores.all(s => s.passed)
    None => matched == total
  }
  {
    reference_index: self.reference_index,
    actual_index: self.actual_index,
    reference: self.reference,
    actual: self.actual,
    passed,
    matched,
    mismatched: total - matched,
    total,
    iterations,
    averages,
  }
}

///|
/// Inspect original per-output scores and verdicts. Count all iterations
/// even when only showing the first. No raw tensors or new bounds are used.
pub fn inspect_accuracy(
  saved : SavedAccuracy,
  all~ : Bool = false,
) -> AccuracySummary raise InputError {
  saved.validate()
  let average = saved.aggregation == "average"
  let pairs = saved.pairs.map(pair => pair.inspect(average, all))
  {
    aggregation: saved.aggregation,
    pairs,
    passed: pairs.all(pair => pair.passed),
  }
}

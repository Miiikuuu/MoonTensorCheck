// SPDX-License-Identifier: Apache-2.0

///|
/// Stored per-output comparisons and error summaries for offline evaluation.
pub using @comparator {
  type SavedAccuracy,
  type SavedPair,
  type SavedScore,
  type ScoreThreshold,
  type ErrorSummary,
  type AccuracySummary,
  type PairSummary,
  type ScoreIteration,
  type ScoreSummary,
}

///|
/// Inspect scores with their saved bounds. Counts include every iteration.
/// Pass all=true to retain every sample in the summary.
pub fn inspect_accuracy(
  saved : SavedAccuracy,
  all? : Bool,
) -> AccuracySummary raise InputError {
  @comparator.inspect_accuracy(saved, all?) catch {
    e => raise input_error(e)
  }
}

///|
/// Take a metrics-only snapshot of a complete in-memory accuracy report.
pub fn saved_accuracy(
  report : AccuracyResult,
) -> SavedAccuracy raise InputError {
  @comparator.saved_accuracy(report) catch {
    e => raise input_error(e)
  }
}

///|
/// Decode one mapping of output names to Polygraphy result objects or
/// Boolean verdicts, using the same validation as saved accuracy records.
pub fn parse_comparison(row : Map[String, Json]) -> Comparison raise InputError {
  @tensor_json.parse_comparison(row) catch {
    e => raise input_error(e)
  }
}

///|
/// Read a native run comparison report or Polygraphy AccuracyResult(s).
pub fn parse_accuracy(text : String) -> Array[SavedAccuracy] raise InputError {
  @tensor_json.parse_accuracy(text) catch {
    e => raise input_error(e)
  }
}

///|
/// Write a Polygraphy AccuracyResults document containing one or more
/// completed comparisons, including thresholds and per-iteration scores.
pub fn accuracy_json(
  reports : ArrayView[AccuracyResult],
) -> String raise InputError {
  @tensor_json.accuracy_json(reports) catch {
    e => raise input_error(e)
  }
}

///|
/// Decode a Polygraphy threshold object for use with saved score rechecks.
pub fn parse_score_threshold(value : Json) -> ScoreThreshold raise InputError {
  @tensor_json.parse_score_threshold(value) catch {
    e => raise input_error(e)
  }
}

///|
/// Select and recheck a saved criterion using one threshold per output.
/// Preserves aggregation unless explicitly overridden.
pub fn reevaluate_with_thresholds(
  results : ArrayView[SavedAccuracy],
  thresholds : Map[String, ScoreThreshold],
  check_average? : Bool,
) -> AccuracyResult raise InputError {
  @comparator.reevaluate_with_thresholds(results, thresholds, check_average?) catch {
    e => raise input_error(e)
  }
}

///|
/// Re-evaluate one saved comparison, retaining any unspecified thresholds.
/// Select a criterion explicitly for files with multiple comparisons.
pub fn reevaluate(
  results : ArrayView[SavedAccuracy],
  metric? : String,
  threshold? : Double,
  threshold_by_name? : Map[String, Double],
  check_error_stat? : String,
  check_error_stat_by_name? : Map[String, String],
  atol? : Double,
  rtol? : Double,
  atol_by_name? : Map[String, Double],
  rtol_by_name? : Map[String, Double],
  check_average? : Bool,
) -> AccuracyResult raise InputError {
  @comparator.reevaluate(
    results,
    metric?,
    threshold?,
    threshold_by_name?,
    check_error_stat?,
    check_error_stat_by_name?,
    atol?,
    rtol?,
    atol_by_name?,
    rtol_by_name?,
    check_average?,
  ) catch {
    e => raise input_error(e)
  }
}

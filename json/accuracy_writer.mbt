// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Write the NumPy-independent AccuracyResults representation used by
// Polygraphy. Keep unavailable statistics null, never approximate them.

///|
fn poly_number(x : Double) -> Json {
  if x.is_nan() {
    Json::number(x, repr="NaN")
  } else if x.is_inf() {
    Json::number(x, repr=if x < 0 { "-Infinity" } else { "Infinity" })
  } else {
    Json::number(x)
  }
}

///|
fn encode_score(
  score : @comparator.SavedScore,
) -> Json raise @comparator.InputError {
  match score {
    Verdict(passed) => Json::boolean(passed)
    Scalar(metric, value, threshold) => {
      let (result, kind, key) = score_kind(metric)
      let fields : Map[String, Json] = {
        "polygraphy_class": Json::string(result),
        "thresholds": {
          "threshold": Json::number(threshold),
          "polygraphy_class": Json::string(kind),
        },
      }
      fields[key] = poly_number(value)
      Json::object(fields)
    }
    Errors(s) => {
      let fields : Map[String, Json] = {
        "polygraphy_class": "OutputCompareResult",
        "thresholds": {
          "check_error_stat": Json::string(s.check_error_stat),
          "atol": Json::number(s.atol),
          "rtol": Json::number(s.rtol),
          "polygraphy_class": "SimpleThreshold",
        },
        "passed": if s.check_error_stat == "elemwise" {
          Json::boolean(s.passed)
        } else {
          Json::null()
        },
      }
      for mode in ["max", "mean", "median", "quantile"] {
        let (a, r) = match s.values.get(mode) {
          Some((a, r)) => (poly_number(a), poly_number(r))
          None => (Json::null(), Json::null())
        }
        fields["\{mode}_absdiff"] = a
        fields["\{mode}_reldiff"] = r
      }
      Json::object(fields)
    }
  }
}

///|
fn encode_accuracy(
  saved : @comparator.SavedAccuracy,
) -> Json raise @comparator.InputError {
  let names = Map([])
  let pairs = []
  for pair in saved.pairs {
    for
      (name, index) in [
        (pair.reference, pair.reference_index),
        (pair.actual, pair.actual_index),
      ] {
      guard names.get(name).unwrap_or(index) == index else {
        raise @comparator.InvalidInput(
          "Polygraphy accuracy export requires unique runner names",
        )
      }
      names[name] = index
    }
    let labels = Json::array([
      Json::string(pair.reference),
      Json::string(pair.actual),
    ])
    let rows = pair.iterations.map(row => {
      let fields = Map([])
      for name, score in row {
        guard name != "polygraphy_class" else {
          raise @comparator.InvalidInput(
            "polygraphy_class is a reserved output name",
          )
        }
        fields[name] = encode_score(score)
      }
      Json::object(fields)
    })
    pairs.push(Json::array([labels, Json::array(rows)]))
  }
  {
    "lst": Json::array(pairs),
    "aggregation": Json::string(saved.aggregation),
    "polygraphy_class": "AccuracyResult",
  }
}

///|
/// Encode completed comparisons for Polygraphy AccuracyResults.load.
/// Python's nonfinite numeric tokens are used only for this wire format.
pub fn accuracy_json(
  reports : ArrayView[@comparator.AccuracyResult],
) -> String raise @comparator.InputError {
  guard !reports.is_empty() else {
    raise @comparator.InvalidInput("no accuracy results to save")
  }
  let results = []
  for report in reports {
    results.push(encode_accuracy(@comparator.saved_accuracy(report)))
  }
  let document : Json = {
    "lst": Json::array(results),
    "polygraphy_class": "AccuracyResults",
  }
  document.stringify()
}

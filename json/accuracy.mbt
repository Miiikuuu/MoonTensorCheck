// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy comparator/struct.py and compare.py encoders.
// Only the explicitly listed result types are decoded.

///|
#derive(FromJson)
priv struct PolyAccuracy {
  lst : Array[((String, String), Array[Map[String, Json]])]
  aggregation : String
  polygraphy_class : String
}

///|
fn score_kind(
  metric : String,
) -> (String, String, String) raise @comparator.InputError {
  match metric {
    "l2" => ("L2Result", "L2Threshold", "l2_norm")
    "cosine" =>
      (
        "CosineSimilarityResult", "CosineSimilarityThreshold", "cosine_similarity",
      )
    "psnr" => ("PsnrResult", "PsnrThreshold", "psnr")
    "snr" => ("SnrResult", "SnrThreshold", "snr")
    "lpips" => ("PerceptualMetricsResult", "LpipsThreshold", "lpips")
    _ => raise @comparator.InvalidInput("unknown saved metric: \{metric}")
  }
}

///|
fn score_number(value : Json?) -> Double raise @comparator.InputError {
  match value {
    Some(Number(x, ..)) if x.is_finite() => x
    Some(String(s)) if special_value(s) is Some(x) => x
    _ => raise @comparator.InvalidInput("missing or invalid score")
  }
}

///|
/// Decode the threshold portion of a score or a thresholds_for response.
/// The caller validates ranges and whether the statistic can be rechecked.
pub fn parse_score_threshold(
  value : Json,
) -> @comparator.ScoreThreshold raise @comparator.InputError {
  guard value is Object(bounds) &&
    bounds.get("polygraphy_class") is Some(String(tag)) else {
    raise @comparator.InvalidInput("missing threshold type")
  }
  if tag == "SimpleThreshold" {
    guard bounds.get("check_error_stat") is Some(String(stat)) else {
      raise @comparator.InvalidInput("invalid saved error thresholds")
    }
    return ErrorLimits(
      stat,
      score_number(bounds.get("atol")),
      score_number(bounds.get("rtol")),
    )
  }
  for metric in ["l2", "cosine", "psnr", "snr", "lpips"] {
    let (_, name, _) = score_kind(metric)
    if name == tag {
      return MetricLimit(metric, score_number(bounds.get("threshold")))
    }
  }
  raise @comparator.InvalidInput("unsupported threshold type: \{tag}")
}

///|
fn parse_errors(
  fields : Map[String, Json],
  stat : String,
  atol : Double,
  rtol : Double,
) -> @comparator.SavedScore raise @comparator.InputError {
  let values = Map([])
  for mode in ["max", "mean", "median", "quantile"] {
    let a = fields.get("\{mode}_absdiff")
    let r = fields.get("\{mode}_reldiff")
    if a is (None | Some(Null)) && r is (None | Some(Null)) {
      continue
    }
    values[mode] = (score_number(a), score_number(r))
  }
  let passed = if stat == "elemwise" {
    match fields.get("passed") {
      Some(True) => true
      Some(False) => false
      _ => raise @comparator.InvalidInput("missing elementwise verdict")
    }
  } else {
    guard values.get(stat) is Some((a, r)) else {
      raise @comparator.InvalidInput("missing saved statistic \{stat}")
    }
    a <= atol || r <= rtol
  }
  Errors({
    values,
    error_quantile: None,
    check_error_stat: stat,
    atol,
    rtol,
    passed,
  })
}

///|
fn parse_score(
  value : Json,
) -> @comparator.SavedScore raise @comparator.InputError {
  if value is (True | False) {
    return Verdict(value is True)
  }
  guard value is Object(fields) &&
    fields.get("polygraphy_class") is Some(String(kind)) &&
    fields.get("thresholds") is Some(bounds) else {
    raise @comparator.InvalidInput("invalid saved output")
  }
  match parse_score_threshold(bounds) {
    ErrorLimits(stat, atol, rtol) if kind == "OutputCompareResult" =>
      parse_errors(fields, stat, atol, rtol)
    MetricLimit(metric, threshold) => {
      let (tag, _, field) = score_kind(metric)
      guard kind == tag else {
        raise @comparator.InvalidInput("invalid threshold for \{kind}")
      }
      Scalar(metric, score_number(fields.get(field)), threshold)
    }
    _ => raise @comparator.InvalidInput("invalid threshold for \{kind}")
  }
}

///|
fn parse_score_row(
  row : Map[String, Json],
) -> Map[String, @comparator.SavedScore] raise @comparator.InputError {
  let scores = Map([])
  for name, field in row {
    scores[name] = parse_score(field) catch {
      @comparator.InvalidInput(msg) =>
        raise @comparator.InvalidInput("\{name}: \{msg}")
    }
  }
  scores
}

///|
/// Decode one ordered mapping of named Polygraphy comparison results.
/// Accept only known result and threshold pairs or Boolean verdicts.
pub fn parse_comparison(
  row : Map[String, Json],
) -> @comparator.Comparison raise @comparator.InputError {
  @comparator.from_scores(parse_score_row(row))
}

///|
fn parse_poly_accuracy(
  value : Json,
) -> @comparator.SavedAccuracy raise @comparator.InputError {
  let doc : PolyAccuracy = @core_json.from_json(value) catch {
    e =>
      raise @comparator.InvalidInput("invalid Polygraphy accuracy record: \{e}")
  }
  guard doc.polygraphy_class == "AccuracyResult" else {
    raise @comparator.InvalidInput("expected AccuracyResult")
  }
  // Polygraphy serializes runner names, without the original integer positions.
  let indices = Map([])
  fn index(name : String) -> Int32 {
    if !indices.contains(name) {
      indices[name] = indices.length()
    }
    indices[name]
  }
  let pairs = doc.lst.map(entry => {
    let ((reference, actual), rows) = entry
    let reference_index = index(reference)
    let actual_index = index(actual)
    let iterations = rows.map(parse_score_row)
    @comparator.SavedPair::{
      reference,
      actual,
      reference_index,
      actual_index,
      iterations,
    }
  })
  let saved : @comparator.SavedAccuracy = {
    aggregation: doc.aggregation,
    pairs,
  }
  saved.validate()
  saved
}

///|
// Python's JSON writer emits bare nonfinite tokens. Only change scalar
// values after an object colon and never touch keys or quoted content.
fn quote_special_scores(text : String) -> String {
  let scanner = @lexbuf.StringScanner(text)
  let output = StringBuilder()
  let mut start = 0
  while scanner.cursor < text.length() {
    let pos = scanner.cursor
    lexscan scanner with longest {
      re"^\"([^\"\\]|\\.)*\"" => ()
      re"^:[ \t\r\n]*(NaN|-?Infinity)" => {
        let token = text[pos + 1:scanner.cursor].trim()
        output.write_view(text[start:pos + 1])
        output.write_char('"')
        output.write_view(token)
        output.write_char('"')
        start = scanner.cursor
      }
      re"^[^\":]+" => ()
      re"^:" => ()
      _ => return text
    }
  }
  if start == 0 {
    return text
  }
  output.write_view(text[start:])
  output.to_string()
}

///|
/// Read a native accuracy report or Polygraphy AccuracyResult(s). Keep
/// available metrics for subsequent re-evaluation, never trust pass counts.
pub fn parse_accuracy(
  text : String,
) -> Array[@comparator.SavedAccuracy] raise @comparator.InputError {
  let value = @core_json.parse(text, reject_duplicate_keys=true) catch {
    cause => {
      guard text.contains("AccuracyResult") else {
        raise @comparator.InvalidInput("invalid accuracy document: \{cause}")
      }
      return decode_special_accuracy(text)
    }
  }
  decode_accuracy(value)
}

///|
// Only a Polygraphy accuracy envelope can opt into non-standard JSON.
fn decode_special_accuracy(
  text : String,
) -> Array[@comparator.SavedAccuracy] raise @comparator.InputError {
  let value = @core_json.parse(
    quote_special_scores(text),
    reject_duplicate_keys=true,
  ) catch {
    e => raise @comparator.InvalidInput("invalid accuracy document: \{e}")
  }
  guard value is Object(fields) &&
    fields.get("polygraphy_class")
    is Some(String("AccuracyResult" | "AccuracyResults")) else {
    raise @comparator.InvalidInput(
      "bare nonfinite scores require Polygraphy accuracy data",
    )
  }
  decode_accuracy(value)
}

///|
fn decode_accuracy(
  value : Json,
) -> Array[@comparator.SavedAccuracy] raise @comparator.InputError {
  guard value is Object(fields) else {
    raise @comparator.InvalidInput("expected accuracy report object")
  }
  match fields.get("polygraphy_class") {
    Some(String("AccuracyResults")) => {
      guard fields.get("lst") is Some(Array(results)) && !results.is_empty() else {
        raise @comparator.InvalidInput("expected nonempty saved comparisons")
      }
      results.map(parse_poly_accuracy)
    }
    Some(String("AccuracyResult")) => [parse_poly_accuracy(value)]
    None if fields.contains("criteria") || fields.contains("comparisons") => {
      let group : @comparator.AccuracyResults = @core_json.from_json(value) catch {
        e =>
          raise @comparator.InvalidInput(
            "invalid native accuracy reports: \{e}",
          )
      }
      guard !group.stopped_early else {
        raise @comparator.InvalidInput(
          "cannot reuse incomplete accuracy reports",
        )
      }
      let checked = @comparator.combine_accuracy(
        group.criteria,
        group.comparisons,
      )
      checked.comparisons.map(@comparator.saved_accuracy)
    }
    None => {
      let report : @comparator.AccuracyResult = @core_json.from_json(value) catch {
        e =>
          raise @comparator.InvalidInput("invalid native accuracy report: \{e}")
      }
      [@comparator.saved_accuracy(report)]
    }
    _ => raise @comparator.InvalidInput("unsupported accuracy document")
  }
}

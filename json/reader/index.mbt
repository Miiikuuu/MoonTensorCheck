// SPDX-License-Identifier: Apache-2.0

///|
priv enum LayoutKind {
  NativeRuns
  PolygraphyRuns
  Feeds
}

///|
priv struct Layout {
  names : Array[String]
  count : Int32
  kind : LayoutKind
  spans : Array[Span]
}

///|
fn header_entry(
  entry : Json,
  polygraphy : Bool,
) -> (String, Array[Json]) raise @mtc.InputError {
  if polygraphy {
    guard entry is Array([String(name), Array(rows)]) else {
      raise @mtc.InvalidInput("invalid Polygraphy runner")
    }
    return (name, rows)
  }
  guard entry is Object(fields) &&
    fields.get("name") is Some(String(name)) &&
    fields.get("iterations") is Some(Array(rows)) else {
    raise @mtc.InvalidInput("invalid runner")
  }
  (name, rows)
}

///|
fn Framer::finish(self : Framer) -> Layout? raise @mtc.InputError {
  guard !self.quoted && self.stack.is_empty() else {
    raise @mtc.InvalidInput("incomplete JSON document")
  }
  let raw = self.metadata.to_bytes()
  // AccuracyResults also uses "lst". Its Python encoder permits bare
  // Infinity/NaN scores, which only the accuracy decoder should accept.
  if self.spans.is_empty() && raw[:].find(b"AccuracyResult") is Some(_) {
    return None
  }
  let doc = @json.parse(@utf8.decode(raw), reject_duplicate_keys=true) catch {
    e => raise @mtc.InvalidInput("invalid run document: \{e}")
  }
  if self.depth != 4 {
    let rows = match doc {
      Array(items) if self.depth == 1 => items
      Object(fields) if self.depth == 2 &&
        !(fields.get("runners") is Some(Array(_))) &&
        !(fields.get("polygraphy_class")
        is Some(String("RunResults" | "AccuracyResult" | "AccuracyResults"))) &&
        !(fields.get("pairs") is Some(Array(_)) &&
        fields.get("aggregation") is Some(String(_))) &&
        fields.get("inputs") is Some(Array(items)) => items
      _ => return None
    }
    guard !rows.is_empty() else { raise @mtc.InvalidInput("empty input data") }
    for i, row in rows {
      guard row is Object(marker) && marker.is_empty() else {
        raise @mtc.InvalidInput("input iteration \{i}: expected an object")
      }
    }
    guard rows.length() == self.spans.length() else { return None }
    return Some({
      names: [],
      count: rows.length(),
      kind: Feeds,
      spans: self.spans,
    })
  }
  guard doc is Object(fields) else { return None }
  let polygraphy = fields.contains("polygraphy_class")
  let items = if polygraphy {
    guard fields.get("polygraphy_class") is Some(String("RunResults")) &&
      fields.get("lst") is Some(Array(runners)) else {
      return None
    }
    runners
  } else {
    guard fields.get("runners") is Some(Array(runners)) else { return None }
    runners
  }
  guard !items.is_empty() else { raise @mtc.InvalidInput("empty runner list") }
  let names = []
  let mut count = 0
  for i, entry in items {
    let (name, rows) = header_entry(entry, polygraphy)
    guard !name.is_blank() else {
      raise @mtc.InvalidInput("runner \{i}: blank name")
    }
    if i == 0 {
      count = rows.length()
      guard count > 0 else {
        raise @mtc.InvalidInput("at least one iteration is required")
      }
    }
    guard count == rows.length() else {
      raise @mtc.InvalidInput(
        "runner \{i} (\{name}): expected \{count} iterations, got \{rows.length()}",
      )
    }
    for j, row in rows {
      guard row is Object(marker) && marker.is_empty() else {
        raise @mtc.InvalidInput(
          "runner \{i}, iteration \{j}: expected an object",
        )
      }
    }
    names.push(name)
  }
  // Unknown extension objects at the same depth must not shift later rows.
  // Let the ordinary parser handle the original document in that case.
  guard count.to_int64() * names.length().to_int64() ==
    self.spans.length().to_int64() else {
    return None
  }
  Some({
    names,
    count,
    kind: if polygraphy {
      PolygraphyRuns
    } else {
      NativeRuns
    },
    spans: self.spans,
  })
}

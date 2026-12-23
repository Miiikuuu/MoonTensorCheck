// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/inspect/subtool/{tactics,diff_tactics}.py.
// Explicit files are strict. Mixed artifact directories may contain other JSON.

///|
let tactic_usage =
  #|Usage: moontensorcheck inspect tactics REPLAY.json [--json]
  #|       moontensorcheck inspect diff-tactics --dir DIR [--json]
  #|       moontensorcheck inspect diff-tactics --good PATH --bad PATH [--json]
  #|  DIR contains good and bad subdirectories. PATH may be a file or directory.

///|
async fn load_tactics(path : String) -> Array[@tactics.Replay] {
  if @fs.kind(path) != Directory {
    return [@tactics.parse(@fs.read_text(path))]
  }
  let result = []
  let names = @fs.readdir(path, include_hidden=false)
  names.sort_by(compare_paths)
  for name in names {
    let file = (@path.Path(path) / @path.Path(name)).to_string()
    if !name.has_suffix(".json") ||
      @fs.kind(file, follow_symlink=false) != Regular {
      continue
    }
    let text = @fs.read_text(file)
    let record = @tactics.parse(text) catch {
      @mtc.InvalidInput(msg) =>
        if text.contains("TacticReplayData") {
          raise @mtc.InvalidInput("\{file}: \{msg}")
        } else {
          continue
        }
    }
    result.push(record)
  }
  guard !result.is_empty() else {
    raise @mtc.InvalidInput("no tactic replays in \{path}")
  }
  result
}

///|
fn print_tactic(name : String, algo : @tactics.Algorithm) -> Unit {
  println(
    "layer \{@json.to_json(name).stringify()} implementation=\{algo.implementation.value} tactic=\{algo.tactic.value}",
  )
  for (label, ports) in [("input", algo.inputs), ("output", algo.outputs)] {
    for port in ports {
      println(
        "  \{label} \{port.dtype} strides=\{@json.to_json(port.strides).stringify()}",
      )
    }
  }
}

///|
async fn inspect_tactics(args : ArrayView[String]) -> Int32 {
  if args.contains("--help") || args.contains("-h") {
    println(tactic_usage)
    return 0
  }
  let json = args.contains("--json")
  let words = args.to_owned().filter(x => x != "--json")
  if words is ["tactics", path] {
    let record = @tactics.parse(@fs.read_text(path))
    if json {
      println(@json.to_json(record).stringify())
    } else {
      for name, algo in record.replay {
        print_tactic(name, algo)
      }
    }
    return 0
  }
  guard words is ["diff-tactics", .. tail] else {
    raise @mtc.InvalidInput(tactic_usage)
  }
  let paths = Map([])
  for i = 0; i < tail.length(); i = i + 2 {
    let key = tail[i]
    guard key is ("--dir" | "--good" | "--bad") &&
      !paths.contains(key) &&
      i + 1 < tail.length() &&
      !tail[i + 1].has_prefix("-") else {
      raise @mtc.InvalidInput(tactic_usage)
    }
    paths[key] = tail[i + 1]
  }
  let root = @path.Path(paths.get("--dir").unwrap_or("."))
  let good = load_tactics(
    paths.get("--good").unwrap_or((root / @path.Path("good")).to_string()),
  )
  let bad = load_tactics(
    paths.get("--bad").unwrap_or((root / @path.Path("bad")).to_string()),
  )
  let diff = @tactics.difference(good, bad)
  if json {
    let report : Json = {
      "good_files": @json.to_json(good.length()),
      "bad_files": @json.to_json(bad.length()),
      "candidates": @json.to_json(diff),
    }
    println(report.stringify())
  } else {
    println(
      "good_files=\{good.length()} bad_files=\{bad.length()} suspect_layers=\{diff.length()}",
    )
    for name, choices in diff {
      for algo in choices {
        print_tactic(name, algo)
      }
    }
  }
  0
}

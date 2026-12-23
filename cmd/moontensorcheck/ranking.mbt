// SPDX-License-Identifier: Apache-2.0

///|
priv struct Ranking {
  top_k : Int32?
  axis : Int32?
  tolerance : Int32?
  tolerances : Map[String, Int32]
}

///|
fn integer_option(
  args : ArrayView[String],
  index : Int32,
  previous : Int32?,
  offset~ : Int32 = 1,
) -> Int32 raise @mtc.InputError {
  let flag = args[index]
  guard previous is None else { raise @mtc.InvalidInput("duplicate \{flag}") }
  guard index + offset < args.length() else {
    raise @mtc.InvalidInput("\{flag} needs an integer")
  }
  @string.parse_int(args[index + offset]) catch {
    _ => raise @mtc.InvalidInput("invalid integer for \{flag}")
  }
}

///|
fn ranking_options(
  indices : Bool,
  top_k : Int32?,
  axis : Int32?,
  tolerance : Int32?,
  tolerances : Map[String, Int32],
) -> Ranking? raise @mtc.InputError {
  if top_k is Some(k) {
    guard k > 0 && !indices else {
      raise @mtc.InvalidInput(
        "--top-k needs positive K and cannot be combined with --indices",
      )
    }
  } else if axis is Some(_) {
    raise @mtc.InvalidInput("--axis requires --top-k")
  } else if !indices {
    guard tolerance is None && tolerances.is_empty() else {
      raise @mtc.InvalidInput("index tolerances require --indices or --top-k")
    }
    return None
  }
  Some({ top_k, axis, tolerance, tolerances, })
}

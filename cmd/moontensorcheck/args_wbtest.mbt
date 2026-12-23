// SPDX-License-Identifier: Apache-2.0

///|
test "help does not require input paths" {
  assert_true(parse_args(["--help"]) is None)
  assert_true(parse_args(["-h"]) is None)
}

///|
test "options can precede or follow the filenames" {
  let args = parse_args([
    "--json", "--atol", "1e-3", "ref.json", "--equal-inf", "test.json", "--rtol",
    "0",
  ]).unwrap()
  assert_true(args.reference == "ref.json" && args.actual == Some("test.json"))
  assert_true(args.json && args.equal_inf)
  assert_true(args.atol == Some(0.001) && args.rtol == Some(0.0))
}

///|
test "omitted tolerances use library defaults" {
  let args = parse_args(["ref.json", "test.json"]).unwrap()
  assert_true(args.atol is None && args.rtol is None)
  assert_false(args.json || args.equal_inf)
}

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

///|
test "limits split on the final colon, and named-only groups preserve defaults" {
  let opt = parse_args([
    "--check-error-stat", "logits:0:quantile", "--error-quantile", "logits:0:0.5",
    "--abs-tol", "logits:0:0.2", "0", "--rel-tol", "scale:0.1", "--infinities-compare-equal",
    "ref.npy", "other.npy",
  ]).unwrap()
  assert_true(opt.check_error_stat is None && opt.error_quantile is None)
  assert_eq(opt.check_error_stat_by_name["logits:0"], "quantile")
  assert_eq(opt.error_quantile_by_name["logits:0"], 0.5)
  assert_eq(opt.atol_by_name["logits:0"], 0.2)
  assert_true(opt.atol == Some(0.0) && opt.rtol is None)
  assert_eq(opt.rtol_by_name["scale"], 0.1)
  assert_true(opt.equal_inf)
}

///|
test "an explicit output override can contain colons or spaces" {
  let opt = parse_args([
    "reference.json", "--atol", "2e-4", "scores:0:1e-3", "actual.json", "--atol-for",
    "final output:1", "0.5", "--rtol-for", "scores:0", "0.05",
  ]).unwrap()
  assert_eq(opt.atol_by_name["scores:0"], 0.001)
  assert_eq(opt.atol_by_name["final output:1"], 0.5)
  assert_eq(opt.rtol_by_name["scores:0"], 0.05)
  assert_true(opt.atol == Some(0.0002))
}

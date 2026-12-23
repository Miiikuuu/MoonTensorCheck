// SPDX-License-Identifier: Apache-2.0

///|
test "LPIPS scores are lazy and inclusive, with per-output overrides" {
  let x = one([1], [0])
  let y = one([1], [1])
  let mut calls = 0
  let score : (@comparator.Tensor, @comparator.Tensor) -> Double raise @comparator.InputError = (
    a,
    b,
  ) => {
    calls += 1
    (b.data[0] - a.data[0]) * 0.1
  }
  let pair = @comparator.compare_lpips(x, y, score~)
  assert_true(pair.passed && pair.checks[0].metric.unwrap().value == 0.1)
  let tight = @comparator.compare_lpips(
    x,
    y,
    score~,
    threshold_by_name=Map([("x", 0.099)]),
  )
  assert_true(!tight.passed && tight.first_failure == Some("x"))
  let mismatch = @comparator.compare_lpips(x, one([], [1]), score~)
  assert_true(
    !mismatch.passed && mismatch.checks[0].metric is None && calls == 2,
  )
}

///|
test "LPIPS rejects invalid results and propagates scorer errors" {
  let x = one([1], [0])
  let mut failures = 0
  for value in [-0.1, @double.not_a_number, @double.infinity] {
    ignore(@comparator.compare_lpips(x, x, score=(_, _) => value)) catch {
      @comparator.InvalidInput(_) => failures += 1
    }
  }
  ignore(
    @comparator.compare_lpips(x, x, score=(_, _) => {
      raise @comparator.InvalidInput("offline")
    }),
  ) catch {
    @comparator.InvalidInput(message) => {
      assert_true(message == "offline")
      failures += 1
    }
  }
  assert_true(failures == 4)
}

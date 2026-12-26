// SPDX-License-Identifier: Apache-2.0

///|
test "input inspection retains global positions and supports models without inputs" {
  let a = sample(2).outputs
  let b = sample(3).outputs
  let blank = @moon_tensor_check.empty_feed()
  for all in [false, true] {
    let streaming = @moon_tensor_check.data_inspector(
      all~,
      histogram=true,
      num_items=2,
    )
    streaming.push(Outputs(a))
    streaming.push(Inputs([blank, b]))
    let result = streaming.finish()
    let expected = @moon_tensor_check.inspect_data(
      Inputs([a, blank, b]),
      all~,
      histogram=true,
      num_items=2,
    )
    assert_eq(@json.to_json(result), @json.to_json(expected))
    assert_eq(result.iteration_count, 3)
    assert_eq(result.runner_count, 0)
    if all {
      assert_true(result.samples[1].tensors.is_empty())
      assert_eq(result.samples[2].iteration, 2)
    } else {
      assert_eq(result.samples.length(), 1)
    }
    ignore(@test.expect_error(() => streaming.finish()))
    ignore(@test.expect_error(() => streaming.push(Outputs(a))))
  }
}

///|
test "closed, empty or mixed inspections cannot produce partial reports" {
  let batch = @moon_tensor_check.from_runs([
    { name: "inputs", iterations: [sample(1)], },
  ])
  let input : @moon_tensor_check.Dataset = Outputs(sample(2).outputs)
  let outputs : @moon_tensor_check.Dataset = Runs(batch)
  let empty = @moon_tensor_check.data_inspector()
  ignore(@test.expect_error(() => empty.finish()))
  for (a, b) in [(input, outputs), (outputs, input)] {
    let inspector = @moon_tensor_check.data_inspector()
    inspector.push(a)
    ignore(@test.expect_error(() => inspector.push(b)))
    ignore(@test.expect_error(() => inspector.push(a)))
    ignore(@test.expect_error(() => inspector.finish()))
  }
}

///|
test "Polygraphy run serialization preserves absent runtime and binary ranks" {
  let input = sample(2)
  let a = @moon_tensor_check.from_runs([
    { name: "CPU", iterations: [{ ..input, runtime: None, }, input], },
  ])
  let b = @moon_tensor_check.from_runs([
    { name: "GPU", iterations: [input, input], },
  ])
  let outputs = @moon_tensor_check.join_runs([a, b])
  let encoded = @moon_tensor_check.polygraphy_json(outputs)
  let copy = @moon_tensor_check.parse_runs(encoded)
  assert_true(copy.runners[0].iterations[0].runtime is None)
  assert_true(copy.runners[0].iterations[1].runtime == Some(0.25))
  assert_true(@moon_tensor_check.compare_accuracy(copy).passed)
  let d = @moon_tensor_check.parse_data(encoded)
  assert_true(@moon_tensor_check.samples(d, runner=1).length() == 2)
  ignore(@test.expect_error(() => @moon_tensor_check.samples(d)))
  ignore(@test.expect_error(() => @moon_tensor_check.samples(d, runner=2)))
  let merged = @moon_tensor_check.merge_data([d], overwrite=true)
  assert_true(@moon_tensor_check.samples(merged).length() == 2)
  ignore(@test.expect_error(() => @moon_tensor_check.merge_data([d])))
}

///|
test "each merge row retains its own values" {
  let first = sample(2).outputs
  let second = sample(3).outputs
  let inputs : @moon_tensor_check.Dataset = Inputs([first, second])
  let single : @moon_tensor_check.Dataset = Outputs(first)
  let target = @moon_tensor_check.concat_data([single, single])
  let combined = @moon_tensor_check.merge_data([target, inputs], overwrite=true)
  let serialized = @moon_tensor_check.data_json(combined, polygraphy=true)
  let restored = @moon_tensor_check.parse_data(serialized)
  let rows = @moon_tensor_check.samples(restored)
  assert_true(rows[0].get("logits").unwrap().data == [1, 2])
  assert_true(rows[1].get("logits").unwrap().data == [1, 3])
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.merge_data([single, inputs], overwrite=true)
    }),
  )
  let report = @moon_tensor_check.inspect_data(
    combined,
    all=true,
    histogram=true,
    num_items=1,
  )
  assert_true(report.iteration_count == 2 && report.samples.length() == 2)
  let row = report.samples[1].tensors[0]
  assert_true(row.mean == Some(2.0) && row.values == Some([1]))
  assert_true(row.histogram.unwrap() == [1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
}

///|
test "inspect handles infinite ranges, nonfinite samples and equal bins" {
  let set = @moon_tensor_check.from_tensors([
    {
      name: "x",
      dtype: "float64",
      shape: [5],
      data: [1.0e308, -1.0e308, 0, @double.not_a_number, @double.infinity],
    },
    { name: "y", dtype: "float64", shape: [], data: [1], },
  ])
  let report = @moon_tensor_check.inspect_data(Outputs(set), histogram=true)
  let row = report.samples[0].tensors[0]
  assert_true(row.mean == Some(0.0) && row.finite == 3)
  assert_true(
    row.nan_count == 1 && row.positive_inf == 1 && row.negative_inf == 0,
  )
  assert_true(row.histogram.unwrap() == [1, 0, 0, 0, 0, 1, 0, 0, 0, 1])
  assert_true(report.samples[0].tensors[1].histogram.unwrap()[5] == 1)
}

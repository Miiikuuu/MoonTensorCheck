// SPDX-License-Identifier: Apache-2.0

///|
test "Polygraphy seed plus iteration, mixed dtypes and scalar input" {
  let metadata = @moon_tensor_check.metadata([
    @moon_tensor_check.spec("a", "float32", [Fixed(2), Fixed(2)]),
    @moon_tensor_check.spec("b", "int8", [Fixed(5)]),
    @moon_tensor_check.spec("x", "float64", []),
  ])
  let loader = @moon_tensor_check.data_loader(metadata, iterations=2, ranges={
    "b": (-2.0, 5.0),
  })
  let b = loader.sample(1)
  let a = loader.sample(0)
  assert_true(
    a.get("a").unwrap().data ==
    [
      0.4170219898223877, 0.7203245162963867, 0.00011437481589382514, 0.3023325800895691,
    ],
  )
  assert_true(a.get("b").unwrap().data == [5, 1, -1, 3, -2])
  assert_true(a.get("x").unwrap().data == [0.0923385947687978])
  assert_true(b.get("b").unwrap().data == [-2, -1, 3, 1, 5])
  assert_true(b.get("x").unwrap().data == [0.3303348210038741])
  assert_true(
    @moon_tensor_check.compare(b, loader.sample(1), atol=0.0, rtol=0.0).passed,
  )
  @moon_tensor_check.check_inputs(metadata, a)
  ignore(@test.expect_error(() => loader.sample(-1)))
  ignore(@test.expect_error(() => loader.sample(2)))
}

///|
test "Torch CPU draws respect integer widths and consume an exact number of words" {
  let shape = [@moon_tensor_check.Dimension::Fixed(4)]
  let metadata = @moon_tensor_check.metadata([
    @moon_tensor_check.spec("narrow", "int8", shape),
    @moon_tensor_check.spec("boundary", "int32", shape),
    @moon_tensor_check.spec("wide", "int64", shape),
    @moon_tensor_check.spec("last", "float64", []),
  ])
  let inputs = @moon_tensor_check.data_loader(metadata, backend=Torch, ranges={
    "narrow": (-8.0, 5.0),
    "boundary": (1.0, 268435456.0),
    "wide": (-1099511627776.0, 17592186044416.0),
    "last": (2.0, 3.0),
  }).sample(0)
  assert_true(inputs.get("narrow").unwrap().data == [-1, -5, -4, 2])
  assert_true(
    inputs.get("boundary").unwrap().data ==
    [13419402, 264314502, 208688065, 92688514],
  )
  assert_true(
    inputs.get("wide").unwrap().data ==
    [4176374091836.0, 2120295073236.0, 14873194496906.0, 9564231546857.0],
  )
  assert_true(inputs.get("last").unwrap().data == [0.5103751722686353])
}

///|
test "Torch CPU half precision wraps an endpoint rounded to one without a redraw" {
  for item in [("float16", 4529), ("bfloat16", 122)] {
    let (dtype, endpoint) = item
    let metadata = @moon_tensor_check.metadata([
      @moon_tensor_check.spec("x", dtype, [Fixed(endpoint + 1)]),
    ])
    let loader = @moon_tensor_check.data_loader(
      metadata,
      backend=Torch,
      iterations=2,
    )
    let second = loader.sample(1)
    let first = loader.sample(0).get("x").unwrap().data
    assert_true(first[0] == 0.7578125 && first[endpoint] == 0)
    assert_true(first.all(x => x >= 0 && x < 1))
    assert_true(
      second.get("x").unwrap().data == loader.sample(1).get("x").unwrap().data,
    )
  }
}

///|
test "shape constraints are shared across inputs and bounded per axis" {
  let metadata = @moon_tensor_check.parse_metadata(
    (
      #|{"inputs":[
      #| {"name":"x","shape":["batch",4],"min_shape":[2,4],"max_shape":[6,4],"dtype":"float32"},
      #| {"name":"mask","shape":["batch",null],"min_shape":[3,1],"dtype":"bool"},
      #| {"name":"axes","shape":[2],"dtype":"int64"}
      #|]}
    ),
  )
  let defaults = @moon_tensor_check.resolve_shapes(metadata)
  assert_true(defaults["x"] == [3, 4] && defaults["mask"] == [3, 1])
  let loader = @moon_tensor_check.data_loader(
    metadata,
    shapes={ "x": [5, 4] },
    constants={ "axes": [0, 1] },
  )
  let data = loader.sample(0)
  @moon_tensor_check.check_inputs(metadata, data)
  assert_true(
    data.get("mask").unwrap().shape == [5, 1] &&
    data.get("axes").unwrap().data == [0, 1],
  )
  let inferred = @moon_tensor_check.from_feed_dict(data)
  let restored = @moon_tensor_check.parse_metadata(
    @json.to_json(inferred).stringify(),
  )
  @moon_tensor_check.check_inputs(restored, data)
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.resolve_shapes(metadata, dimensions={ "batch": 2 })
    }),
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.resolve_shapes(metadata, shapes={
        "x": [4, 4],
        "mask": [5, 1],
      })
    }),
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.resolve_shapes(metadata, shapes={ "x": [3, 5] })
    }),
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.data_loader(metadata, ranges={ "axes": (0.1, 2.0) })
    }),
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.data_loader(metadata, seed=0xffffffffU, iterations=2)
    }),
  )
}

///|
test "cache replay does not mutate or silently reinterpret the source" {
  let values = @moon_tensor_check.from_tensors([
    {
      name: "image",
      dtype: "float64",
      shape: [1, 2, 2, 3],
      data: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    },
  ])
  let inputs = @moon_tensor_check.input_cache(Inputs([values, values]))
  let target = @moon_tensor_check.metadata([
    @moon_tensor_check.spec("x", "float32", [Dynamic, Fixed(2)]),
  ])
  let adapted = inputs.adapt(
    target,
    mapping={ "x": "image" },
    permutations={ "x": [0, 2, 3, 1] },
    cast=true,
    reshape=true,
  )
  let result = adapted.sample(1, metadata=target).get("x").unwrap()
  assert_true(adapted.length() == 2 && result.shape == [6, 2])
  assert_true(result.data == [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11])
  let source = inputs.sample(1).get("image").unwrap()
  assert_true(
    source.dtype == "float64" &&
    source.data[1] == 1 &&
    source.shape == [1, 2, 2, 3],
  )
  ignore(@test.expect_error(() => inputs.sample(2)))
  ignore(@test.expect_error(() => inputs.sample(0, metadata=target)))
  ignore(
    @test.expect_error(() => {
      inputs.adapt(target, mapping={ "x": "image" }, cast=true)
    }),
  )
  ignore(
    @test.expect_error(() => {
      inputs.adapt(target, mapping={ "x": "image" }, reshape=true)
    }),
  )
}

///|
test "empty dimensions are safe to permute, ambiguous reshapes fail" {
  let row = @moon_tensor_check.from_tensors([
    { name: "x", dtype: "float32", shape: [0, 2147483647, 3], data: [], },
  ])
  let target = @moon_tensor_check.metadata([
    @moon_tensor_check.spec("x", "float32", [
      Fixed(3),
      Fixed(0),
      Fixed(2147483647),
    ]),
  ])
  let result = @moon_tensor_check.coerce_inputs(row, target, permutations={
    "x": [2, 0, 1],
  })
  assert_true(result.get("x").unwrap().data.is_empty())
  let ambiguous = @moon_tensor_check.metadata([
    @moon_tensor_check.spec("x", "float32", [Fixed(0), Dynamic]),
  ])
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.coerce_inputs(row, ambiguous, reshape=true)
    }),
  )
}

///|
test "integer draws can put a floating-point draw across a state boundary" {
  let metadata = @moon_tensor_check.metadata([
    @moon_tensor_check.spec("b", "int32", [Fixed(623)]),
    @moon_tensor_check.spec("x", "float64", [Fixed(2)]),
  ])
  let loader = @moon_tensor_check.data_loader(metadata, seed=13U)
  let sample = loader.sample(0)
  assert_true(
    sample.get("x").unwrap().data == [0.9452596147999075, 0.959969213401075],
  )
}

///|
test "zero-input feeds round trip without making empty comparisons valid" {
  let metadata = @moon_tensor_check.metadata([])
  let sample = @moon_tensor_check.data_loader(metadata, iterations=2).sample(1)
  assert_true(sample.is_empty())
  @moon_tensor_check.check_inputs(metadata, sample)
  let feeds : @moon_tensor_check.Dataset = Inputs([
    sample,
    @moon_tensor_check.empty_feed(),
  ])
  for polygraphy in [false, true] {
    let text = @moon_tensor_check.data_json(feeds, polygraphy~)
    let samples = @moon_tensor_check.samples(
      @moon_tensor_check.parse_data(text),
    )
    assert_eq(samples.length(), 2)
    assert_true(samples.all(t => t.is_empty()))
  }
  ignore(@test.expect_error(() => @moon_tensor_check.from_tensors([])))
  ignore(@test.expect_error(() => @moon_tensor_check.compare(sample, sample)))
  assert_false(@moon_tensor_check.validate(sample).passed)
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.from_runs([
        { name: "invalid", iterations: [{ outputs: sample, runtime: None, }], },
      ])
    }),
  )
}

///|
test "normal sampler follows NumPy RandomState paired draw order" {
  let sample = @moon_tensor_check.normal_sampler(seed=1U)
  for
    x in [
      1.6243453636632417, -0.6117564136500754, -0.5281717522634557, -1.0729686221561705,
      0.8654076293246785, -2.3015386968802827, 1.74481176421648, -0.7612069008951028,
    ] {
    assert_true((sample() - x).abs() < 1.0e-14)
  }
}

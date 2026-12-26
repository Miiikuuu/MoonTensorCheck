// SPDX-License-Identifier: Apache-2.0

///|
test "inspector statistics are scalars and can be replaced without stale ports" {
  let original : Json = {
    "Layers": [
      {
        "Name": "add",
        "Inputs": [{ "Name": "x", "Dimensions": [-1] }],
        "Outputs": [{ "Name": "y" }],
      },
      { "Name": "next", "Inputs": [{ "Name": "y" }] },
    ],
    "Bindings": ["x", "y"],
  }
  let before = original.stringify()
  let sample = @mtc.parse_data(
    (
      #|{"tensors":[{"name":"y","shape":[2],"dtype":"float32","data":[-2,3]}]}
    ),
  )
  let report = combine_tensor_info(original, sample)
  let stats : Json = {
    "min": -2,
    "max": 3,
    "avg": 0.5,
    "count": 2,
    "dtype": "float32",
    "shape": [2],
  }
  let annotated : Json = { "Name": "y", "TensorStatistics": stats }
  let expected : Json = {
    "Layers": [
      {
        "Name": "add",
        "Inputs": [{ "Name": "x", "Dimensions": [-1] }],
        "Outputs": [annotated],
      },
      { "Name": "next", "Inputs": [annotated] },
    ],
    "Bindings": ["x", "y"],
    "TensorInfo": {
      "source": "MoonTensorCheck",
      "runner": null,
      "iteration": 0,
      "matched_tensors": 1,
      "matched_ports": 2,
      "total_ports": 3,
      "unmatched_tensors": [],
    },
  }
  assert_true(original.stringify() == before)
  assert_true(report == expected)
  assert_true(combine_tensor_info(report, sample) == expected)
  let other = @mtc.parse_data(
    (
      #|{"tensors":[{"name":"x","shape":[1],"dtype":"float32","data":[100]}]}
    ),
  )
  assert_true(
    combine_tensor_info(report, other) == combine_tensor_info(original, other),
  )
  assert_true(report == expected)
}

///|
test "do not overwrite another tool's statistics" {
  let data = @mtc.parse_data(
    (
      #|{"tensors":[{"name":"x","shape":[1],"dtype":"float32","data":[1]}]}
    ),
  )
  let layer : Json = { "Inputs": [{ "Name": "x" }] }
  let foreign : Json = {
    "Layers": [layer],
    "TensorInfo": { "source": "custom" },
  }
  ignore(@test.expect_error(() => combine_tensor_info(foreign, data)))
  let occupied : Json = {
    "Layers": [
      { "Outputs": [{ "Name": "x", "TensorStatistics": { "max": 20 } }] },
    ],
  }
  ignore(@test.expect_error(() => combine_tensor_info(occupied, data)))
  ignore(
    @test.expect_error(() => {
      combine_tensor_info({ "Layers": [layer] }, Inputs([]))
    }),
  )
}

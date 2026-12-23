// SPDX-License-Identifier: Apache-2.0

///|
test "pack interleaved two-channel images, repeat channel two and scale to [-1, 1]" {
  let pixels = 31 * 33
  let input : @mtc.Tensor = {
    name: "image",
    dtype: "uint8",
    shape: [31, 33, 2],
    data: ReadOnlyArray::from_array(
      Array::makei(pixels * 2, i => if i % 2 == 0 { 0.0 } else { 255.0 }),
    ),
  }
  let image = pack_image(input, "reference").unpack()
  assert_true(image.shape == [1, 3, 31, 33])
  for i, x in image.data {
    assert_true(x == (if i < pixels { -1.0 } else { 1.0 }))
  }
}

///|
test "session opens lazily, close is idempotent and use after close fails" {
  let scorer = Scorer::new(Memory(b""))
  let a = @mtc.from_tensors([
    { name: "x", shape: [], dtype: "float32", data: [1.0], },
  ])
  let b = @mtc.from_tensors([
    { name: "x", shape: [1], dtype: "float32", data: [1.0], },
  ])
  let result = scorer.compare(a, b)
  assert_true(!result.passed && scorer.session is None)
  scorer.close()
  scorer.close()
  let mut failed = false
  ignore(scorer.compare(a, b)) catch {
    @mtc.InvalidInput(msg) => failed = msg.contains("closed")
  }
  assert_true(failed)
}

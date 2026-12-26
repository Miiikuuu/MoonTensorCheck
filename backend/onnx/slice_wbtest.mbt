// SPDX-License-Identifier: Apache-2.0

///|
test "metadata lengths use checked 64-bit arithmetic without a payload" {
  let tensor : Weight = {
    name: "x",
    dtype: "float32",
    shape: [65536, 65536],
    external_data: Some("unavailable.bin"),
  }
  assert_eq(tensor.storage_length(), 17179869184L)
  ignore(@test.expect_error(() => tensor.byte_count()))
  let odd = { ..tensor, dtype: "int4", shape: [3, 3], }
  assert_eq(odd.storage_length(), 5L)
  let packed = { ..tensor, dtype: "int2", shape: [3, 3], }
  assert_eq(packed.storage_length(), 3L)
  let scalar = { ..tensor, shape: [], }
  assert_eq(scalar.storage_length(), 4L)
  let empty = { ..tensor, shape: [@int.MAX_VALUE, @int.MAX_VALUE, 9, 0], }
  assert_eq(empty.storage_length(), 0L)
  let product = { ..tensor, shape: [@int.MAX_VALUE, @int.MAX_VALUE, 3], }
  let bytes = { ..tensor, shape: [@int.MAX_VALUE, @int.MAX_VALUE], }
  ignore(@test.expect_error(() => product.storage_length()))
  ignore(@test.expect_error(() => bytes.storage_length()))
}

///|
test "packed weight splitting keeps nibbles and clears unused bits" {
  let raw = b"\x10\x32\x54\x76\x98\xba"
  // Two rows of six FP4 values. Each rank gets three nibbles per row.
  assert_eq(partition_bytes(raw, 4, 2, 6, 2, 0).to_owned(), b"\x10\x62\x87")
  assert_eq(partition_bytes(raw, 4, 2, 6, 2, 1).to_owned(), b"\x43\x95\xba")
  assert_eq(partition_bytes(raw[:3], 4, 1, 6, 2, 1).to_owned(), b"\x43\x05")
  assert_eq(partition_bytes(raw, 4, 3, 4, 2, 0).to_owned(), b"\x10\x54\x98")
  assert_eq(partition_bytes(raw, 8, 1, 6, 3, 2).to_owned(), b"\x98\xba")
}

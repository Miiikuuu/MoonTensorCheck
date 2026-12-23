// SPDX-License-Identifier: Apache-2.0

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

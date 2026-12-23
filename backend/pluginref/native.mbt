// SPDX-License-Identifier: Apache-2.0

///|
#cfg(target="native")
#borrow(data, scale, bias)
extern "C" fn normalize_f32(
  data : ReadOnlyArray[Double],
  scale : ReadOnlyArray[Double],
  bias : ReadOnlyArray[Double],
  groups : Int32,
  span : Int32,
  epsilon : Double,
) -> ReadOnlyArray[Double] = "mtc_pluginref_normalize_f32"

///|
#cfg(target="native")
fn fast_f32(
  data : ReadOnlyArray[Double],
  scale : ReadOnlyArray[Double],
  bias : ReadOnlyArray[Double],
  groups : Int32,
  span : Int32,
  epsilon : Double,
) -> ReadOnlyArray[Double]? {
  if data.length() < 128 {
    return None
  }
  let result = normalize_f32(data, scale, bias, groups, span, epsilon)
  if result.length() == data.length() {
    Some(result)
  } else {
    None
  }
}

///|
#cfg(not(target="native"))
fn fast_f32(
  _data : ReadOnlyArray[Double],
  _scale : ReadOnlyArray[Double],
  _bias : ReadOnlyArray[Double],
  _groups : Int32,
  _span : Int32,
  _epsilon : Double,
) -> ReadOnlyArray[Double]? {
  None
}

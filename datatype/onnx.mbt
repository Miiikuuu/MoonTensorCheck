// SPDX-License-Identifier: Apache-2.0

///|
/// Numeric tensor element codes shared by ONNX TensorProto and ONNX Runtime.
pub fn DataType::onnx(self : DataType) -> Int32 {
  match self {
    F32 => 1
    U8 => 2
    I8 => 3
    U16 => 4
    I16 => 5
    I32 => 6
    I64 => 7
    Boolean => 9
    F16 => 10
    F64 => 11
    U32 => 12
    U64 => 13
    BF16 => 16
  }
}

///|
/// Parse ONNX numeric tensor dtypes. Strings, complex and packed values
/// require representations outside the dense numeric tensor contract.
pub fn DataType::from_onnx(code : Int32) -> DataType? {
  match code {
    1 => Some(F32)
    2 => Some(U8)
    3 => Some(I8)
    4 => Some(U16)
    5 => Some(I16)
    6 => Some(I32)
    7 => Some(I64)
    9 => Some(Boolean)
    10 => Some(F16)
    11 => Some(F64)
    12 => Some(U32)
    13 => Some(U64)
    16 => Some(BF16)
    _ => None
  }
}

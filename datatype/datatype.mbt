// SPDX-License-Identifier: Apache-2.0

///|
/// Numeric storage types supported by MoonTensorCheck. The comparator
/// represents each value as a Double. Integral values must remain exact.
#derive(Eq, Debug)
pub(all) enum DataType {
  Boolean
  I8
  I16
  I32
  I64
  U8
  U16
  U32
  U64
  F16
  BF16
  F32
  F64
}

///|
/// Parse a canonical tensor dtype. Aliases belong to the format adapter.
pub fn DataType::parse(name : String) -> DataType? {
  match name {
    "bool" => Some(Boolean)
    "int8" => Some(I8)
    "int16" => Some(I16)
    "int32" => Some(I32)
    "int64" => Some(I64)
    "uint8" => Some(U8)
    "uint16" => Some(U16)
    "uint32" => Some(U32)
    "uint64" => Some(U64)
    "float16" => Some(F16)
    "bfloat16" => Some(BF16)
    "float32" => Some(F32)
    "float64" => Some(F64)
    _ => None
  }
}

///|
/// Return the name used in tensor documents and tensor metadata.
pub fn DataType::name(self : DataType) -> String {
  match self {
    Boolean => "bool"
    I8 => "int8"
    I16 => "int16"
    I32 => "int32"
    I64 => "int64"
    U8 => "uint8"
    U16 => "uint16"
    U32 => "uint32"
    U64 => "uint64"
    F16 => "float16"
    BF16 => "bfloat16"
    F32 => "float32"
    F64 => "float64"
  }
}

///|
/// Bytes per element in a packed tensor.
pub fn DataType::itemsize(self : DataType) -> Int32 {
  match self {
    Boolean | I8 | U8 => 1
    I16 | U16 | F16 | BF16 => 2
    I32 | U32 | F32 => 4
    I64 | U64 | F64 => 8
  }
}

///|
/// Floating-point values may include NaN and either sign of infinity.
pub fn DataType::is_floating(self : DataType) -> Bool {
  self is (F16 | BF16 | F32 | F64)
}

///|
/// Floating dtypes are metadata until actual serialization. Integer inputs
/// must fit both their declared type and the consecutive safe integer range
/// of binary64. Booleans are represented numerically as zero and one.
pub fn DataType::accepts(self : DataType, value : Double) -> Bool {
  if self.is_floating() {
    return true
  }
  if !value.is_finite() || value.trunc() != value {
    return false
  }
  match self {
    Boolean => value == 0 || value == 1
    I8 => value >= -128 && value <= 127
    U8 => value >= 0 && value <= 255
    I16 => value >= -32768 && value <= 32767
    U16 => value >= 0 && value <= 65535
    I32 => value >= -2147483648.0 && value <= 2147483647.0
    U32 => value >= 0 && value <= 4294967295.0
    I64 => value.abs() <= 9007199254740991.0
    U64 => value >= 0 && value <= 9007199254740991.0
    _ => true
  }
}

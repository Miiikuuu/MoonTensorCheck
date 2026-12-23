// SPDX-License-Identifier: Apache-2.0

///|
fn TensorSpec::bounds(self : TensorSpec, i : Int32) -> (Int32, Int32) {
  let lo = self.min_shape.map(dims => dims[i]).unwrap_or(0)
  let hi = self.max_shape.map(dims => dims[i]).unwrap_or(@int.MAX_VALUE)
  (lo, hi)
}

///|
priv struct Bounds {
  lo : Int32
  hi : Int32
  has_min : Bool
  has_max : Bool
}

///|
fn TensorMetadata::symbols(
  self : TensorMetadata,
  shapes : Map[String, ReadOnlyArray[Int32]],
) -> Map[String, Bounds] raise @comparator.InputError {
  let ranges : Map[String, Bounds] = Map([])
  let mut used = 0
  for item in self.inputs {
    let supplied = shapes.get(item.name)
    if supplied is Some(dims) {
      used += 1
      guard dims.length() == item.shape.length() else {
        raise @comparator.InvalidInput("\{item.name}: invalid input rank")
      }
    }
    for i, dim in item.shape {
      let (lo, hi) = item.bounds(i)
      if supplied is Some(dims) {
        guard dims[i] >= lo &&
          dims[i] <= hi &&
          !(dim is Fixed(n) && n != dims[i]) else {
          raise @comparator.InvalidInput(
            "\{item.name}: incompatible dimension \{dims[i]} on axis \{i}",
          )
        }
      }
      if dim is Symbol(name) {
        let range = ranges
          .get(name)
          .unwrap_or({
            lo: 0,
            hi: @int.MAX_VALUE,
            has_min: false,
            has_max: false,
          })
        let lower = range.lo.max(supplied.map(s => s[i]).unwrap_or(lo))
        let upper = range.hi.min(supplied.map(s => s[i]).unwrap_or(hi))
        guard lower <= upper else {
          raise @comparator.InvalidInput("conflicting dimensions for \{name}")
        }
        ranges[name] = {
          lo: lower,
          hi: upper,
          has_min: range.has_min ||
          item.min_shape is Some(_) ||
          supplied is Some(_),
          has_max: range.has_max ||
          item.max_shape is Some(_) ||
          supplied is Some(_),
        }
      }
    }
  }
  guard used == shapes.length() else {
    raise @comparator.InvalidInput("shape override for unknown input")
  }
  ranges
}

///|
/// Resolve shapes with explicit per-input or per-symbol values. Without
/// overrides choose the minimum, then maximum, then one for dynamic axes.
pub fn TensorMetadata::resolve(
  self : TensorMetadata,
  shapes~ : Map[String, ReadOnlyArray[Int32]] = Map([]),
  dimensions~ : Map[String, Int32] = Map([]),
) -> Map[String, ReadOnlyArray[Int32]] raise @comparator.InputError {
  let ranges = self.symbols(shapes)
  for name, value in dimensions {
    guard ranges.get(name) is Some(bounds) &&
      value >= bounds.lo &&
      value <= bounds.hi else {
      raise @comparator.InvalidInput(
        "unknown or out-of-bounds dimension \{name}=\{value}",
      )
    }
  }
  let resolved = Map([])
  for item in self.inputs {
    let dims = match shapes.get(item.name) {
      Some(explicit) => explicit
      None =>
        item.shape.mapi((i, dim) => {
          match dim {
            Fixed(n) => n
            Dynamic =>
              if item.min_shape is Some(min) {
                min[i]
              } else if item.max_shape is Some(max) {
                max[i]
              } else {
                1
              }
            Symbol(name) => {
              let bounds = ranges[name]
              if dimensions.get(name) is Some(value) {
                value
              } else if bounds.has_min {
                bounds.lo
              } else if bounds.has_max {
                bounds.hi
              } else {
                1
              }
            }
          }
        })
    }
    ignore(@comparator.element_count(item.name, dims))
    resolved[item.name] = dims
  }
  resolved
}

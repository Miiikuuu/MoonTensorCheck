// SPDX-License-Identifier: Apache-2.0

///|
/// Load a numeric NumPy array. The optional name defaults to "array".
pub fn load_npy(bytes : BytesView, name? : String) -> Tensors raise InputError {
  @numpy.load_npy(bytes, name?) catch {
    e => raise input_error(e)
  }
}

///|
/// Encode one tensor in its declared NumPy storage precision.
pub fn save_npy(tensor : Tensor) -> Bytes raise InputError {
  @numpy.save_npy(tensor) catch {
    e => raise input_error(e)
  }
}

///|
/// Read an NPZ archive in memory. By default the decoded NPY members may
/// total at most 256 MiB and the archive may contain at most 65,535 entries.
pub fn load_npz(
  bytes : BytesView,
  max_uncompressed_bytes? : Int32,
  max_entries? : Int32,
) -> Tensors raise InputError {
  @numpy.load_npz(bytes, max_uncompressed_bytes?, max_entries?) catch {
    e => raise input_error(e)
  }
}

///|
/// Save an ordered tensor set as compressed or stored NPY members.
pub fn save_npz(
  tensors : Tensors,
  compressed? : Bool,
) -> Bytes raise InputError {
  @numpy.save_npz(tensors, compressed?) catch {
    e => raise input_error(e)
  }
}

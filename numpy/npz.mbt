// SPDX-License-Identifier: Apache-2.0

///|
/// Decode an NPZ archive in central-directory order, without extracting
/// files. The limits apply before expanding compressed entries.
pub fn load_npz(
  bytes : BytesView,
  max_uncompressed_bytes~ : Int32 = 268435456,
  max_entries~ : Int32 = 65535,
) -> @comparator.Tensors raise @comparator.InputError {
  guard max_uncompressed_bytes > 0 && max_entries > 0 else {
    raise @comparator.InvalidInput("NPZ limits must be positive")
  }
  let limits = @zip.ReadLimits(
    max_entries~,
    max_entry_uncompressed_bytes=max_uncompressed_bytes,
    max_total_uncompressed_bytes=max_uncompressed_bytes,
  )
  let archive = @zip.read_all(bytes, limits~) catch {
    e => raise @comparator.InvalidInput("invalid NPZ: \{e}")
  }
  let tensors = []
  for entry in archive.entries() {
    let path = entry.name()
    guard path.strip_suffix(".npy") is Some(stem) else {
      raise @comparator.InvalidInput("unexpected NPZ member \{path}")
    }
    let name = stem.to_owned()
    let t = decode_array(entry.data(), name) catch {
      @comparator.InvalidInput(msg) =>
        raise @comparator.InvalidInput("\{path}: \{msg}")
    }
    tensors.push(t)
  }
  @comparator.from_tensors(tensors)
}

///|
/// Save one named NPY member per tensor. By default use DEFLATE. Restrict
/// emitted member names to relative paths without parent references.
pub fn save_npz(
  tensors : @comparator.Tensors,
  compressed~ : Bool = true,
) -> Bytes raise @comparator.InputError {
  let archive = @zip.Archive()
  for t in tensors.tensors() {
    let name = t.name
    guard !name.has_prefix("/") &&
      !name.contains("\\") &&
      !name.contains("\u0000") &&
      !name.contains(":") &&
      !name.split("/").any(part => part == ".." || part == "." || part == "") else {
      raise @comparator.InvalidInput("invalid NPZ output name \{name}")
    }
    let data = encode_array(t)
    archive.insert(
      name + ".npy",
      data,
      compression=if compressed { Deflate } else { Store },
    )
  }
  @zip.write(archive) catch {
    e => raise @comparator.InvalidInput("cannot write NPZ: \{e}")
  }
}

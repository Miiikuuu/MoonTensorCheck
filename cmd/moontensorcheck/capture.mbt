// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's IterationWriter and _InputBlobWriter.
// Keep raw inputs and live outputs independent of comparison and postprocessing.

///|
priv struct RunCapture {
  inputs : String?
  outputs : String?
  blobs : String?
  polygraphy : Bool
}

///|
fn path_contains(parent : String, child : String) -> Bool {
  let sep = @path.sep.to_string()
  let prefix = if parent.has_suffix(sep) { parent } else { parent + sep }
  child == parent || child.has_prefix(prefix)
}

///|
// A blob root may also contain ordinary files, especially when it is the
// current directory. Only the numbered iteration directories are reserved.
fn numbered_child(parent : String, child : String) -> Bool {
  let sep = @path.sep.to_string()
  let suffix = child[parent.length():].trim_start(chars=sep)
  let name = suffix.before(sep).unwrap_or(suffix)
  name.length() == 10 && name.iter().all(c => c is ('0'..<='9'))
}

///|
// Validate paths before building a model or writing any files. Compare
// complete components so "feeds" and "feeds-2" are independent.
async fn RunCapture::check_paths(
  self : RunCapture,
  inputs : ArrayView[String],
  outputs : ArrayView[String],
  other : ArrayView[String?],
  streaming : Bool,
  check_existing~ : Bool,
) -> Unit {
  let destinations = Map([])
  for option in [self.inputs, self.outputs, self.blobs, ..other] {
    if option is Some(path) {
      let key = @path.Path(path).resolve().to_string()
      guard !destinations.contains(key) else {
        raise @mtc.InvalidInput("duplicate output destination: \{path}")
      }
      destinations[key] = true
    }
  }
  for option in [self.inputs, self.outputs, self.blobs] {
    guard option is Some(path) else { continue }
    let target = @path.Path(path).resolve().to_string()
    for group in [inputs, outputs] {
      for source in group {
        let load = @path.Path(source).resolve().to_string()
        guard !path_contains(target, load) && !path_contains(load, target) else {
          raise @mtc.InvalidInput(
            "overlapping load and save paths: \{source}, \{path}",
          )
        }
      }
    }
    for peer, _ in destinations {
      if peer != target &&
        path_contains(target, peer) &&
        (option != self.blobs || numbered_child(target, peer)) {
        raise @mtc.InvalidInput("nested output destinations: \{path}, \{peer}")
      }
    }
    if !streaming && option != self.blobs {
      let ext = @path.Path(path).extname().to_owned().to_lower()
      guard ext is ("" | ".json") ||
        (!self.polygraphy && ext is (".npy" | ".npz" | ".pb")) else {
        raise @mtc.InvalidInput(
          "expected a .json, .npy, .npz, .pb or directory output: \{path}",
        )
      }
    }
    if check_existing && @fs.exists(path) {
      guard @fs.kind(path, follow_symlink=false) == Directory else {
        raise @mtc.InvalidInput("output path already exists: \{path}")
      }
      if option == self.blobs {
        guard !@fs.exists(iteration_stem(path, 0)) else {
          raise @mtc.InvalidInput(
            "input blob iteration already exists in \{path}",
          )
        }
      } else {
        let dir = @fs.opendir(path)
        defer dir.close()
        guard (streaming || @path.Path(path).extname().is_empty()) &&
          dir.next(include_hidden=true) is None else {
          raise @mtc.InvalidInput(
            "\{path}: expected a new file or empty iteration directory",
          )
        }
      }
    }
  }
}

///|
// Require one filename component per model input. Create each numbered
// directory exclusively, even when the root is the current directory.
async fn save_input_blobs(
  root : String,
  index : Int32,
  feed : @mtc.Tensors,
) -> Unit {
  let tensors = feed.tensors()
  for t in tensors {
    if t.name.is_blank() ||
      t.name is ("." | "..") ||
      t.name.contains_any(chars="/\\\u0000") {
      let name = @json.to_json(t.name).stringify()
      raise @mtc.InvalidInput("input blob requires a single filename: \{name}")
    }
  }
  let path = iteration_stem(root, index)
  @fs.mkdir(path, recursive=true, allow_existing=false)
  errdefer @fs.remove(path, allow_missing=true)
  let dir = @fs.opendir(path)
  defer dir.close()
  let created = []
  errdefer (for name in created {
    dir.remove(name, allow_missing=true)
  })
  for t in tensors {
    let name = t.name + ".bin"
    let bytes = @mtc.tensor_bytes(t)
    let file = dir.open(name, mode=WriteOnly, create_mode=CreateNew)
    defer file.close()
    created.push(name)
    file.write(bytes)
  }
}

///|
async fn RunCapture::save_dataset(
  self : RunCapture,
  path : String,
  data : @mtc.Dataset,
) -> Unit {
  if @path.Path(path).extname().is_empty() {
    split_data(path, data, self.polygraphy)
  } else {
    save_data(path, data, self.polygraphy)
  }
}

///|
async fn RunCapture::save_cached(
  self : RunCapture,
  cache : @mtc.DataLoaderCache,
  runs : @mtc.RunResults,
) -> Unit {
  self.save_feeds(cache)
  if self.outputs is Some(path) {
    self.save_dataset(path, Runs(runs))
  }
}

///|
async fn RunCapture::save_feeds(
  self : RunCapture,
  cache : @mtc.DataLoaderCache,
) -> Unit {
  if self.blobs is Some(path) {
    for i in 0..<cache.length() {
      save_input_blobs(path, i, cache.sample(i))
    }
  }
  if self.inputs is Some(path) {
    self.save_dataset(path, cache.inputs())
  }
}

///|
async fn RunCapture::open_stream(self : RunCapture) -> Unit {
  for destination in [self.inputs, self.outputs] {
    if destination is Some(path) {
      prepare_directory(path)
    }
  }
}

///|
async fn RunCapture::save_sample(
  self : RunCapture,
  index : Int32,
  feed : @mtc.Tensors,
  runs : @mtc.RunResults,
) -> Unit {
  if self.blobs is Some(path) {
    save_input_blobs(path, index, feed)
  }
  if self.inputs is Some(path) {
    save_data(iteration_path(path, index), Outputs(feed), self.polygraphy)
  }
  if self.outputs is Some(path) {
    save_data(iteration_path(path, index), Runs(runs), self.polygraphy)
  }
}

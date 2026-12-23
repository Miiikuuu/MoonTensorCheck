// SPDX-License-Identifier: Apache-2.0

///|
// Keep execution of Python programs explicit. A positional path never
// selects a framework adapter, even if the file extension is .py or .pt.
priv struct FrameworkArgs {
  options : Map[String, String]
  lists : Map[String, Array[String]]
  mut timeout : Int32?
}

///|
fn FrameworkArgs::new() -> FrameworkArgs {
  { options: {}, lists: {}, timeout: None, }
}

///|
fn FrameworkArgs::consume(
  self : FrameworkArgs,
  args : ArrayView[String],
  i : Int32,
) -> Int32 raise @mtc.InputError {
  let key = args[i]
  match key {
    "--worker-timeout-ms" => {
      let timeout = integer_option(args, i, self.timeout)
      guard timeout > 0 else {
        raise @mtc.InvalidInput("worker timeout must be positive")
      }
      self.timeout = Some(timeout)
      i + 2
    }
    "--freeze-graph" | "--allow-growth" | "--xla" => {
      guard !self.options.contains(key) else {
        raise @mtc.InvalidInput("duplicate \{key}")
      }
      self.options[key] = ""
      i + 1
    }
    "--pyt"
    | "--pyt-loader"
    | "--pyt-input-metadata"
    | "--pyt-device"
    | "--tf"
    | "--tf-format"
    | "--tf-signature"
    | "--ckpt"
    | "--tf-device"
    | "--tf-threads"
    | "--gpu-memory-fraction"
    | "--save-timeline"
    | "--save-pb"
    | "--save-tensorboard" => {
      guard !self.options.contains(key) &&
        i + 1 < args.length() &&
        !args[i + 1].has_prefix("-") &&
        !args[i + 1].is_blank() else {
        raise @mtc.InvalidInput("duplicate or missing \{key}")
      }
      self.options[key] = args[i + 1]
      i + 2
    }
    "--pyt-outputs" | "--tf-inputs" | "--tf-outputs" => {
      let end = list_end(args, i + 1)
      guard !self.lists.contains(key) && end > i + 1 else {
        raise @mtc.InvalidInput("duplicate or missing \{key}")
      }
      self.lists[key] = args[i + 1:end].to_owned()
      end
    }
    _ => i
  }
}

///|
fn FrameworkArgs::append(
  self : FrameworkArgs,
  selected : Array[RunnerSpec],
) -> Unit raise @mtc.InputError {
  for key in self.options.keys().collect() + self.lists.keys().collect() {
    let flag = if key.has_prefix("--pyt") { "--pyt" } else { "--tf" }
    guard self.options.contains(flag) else {
      raise @mtc.InvalidInput("\{key} requires \{flag} FILE")
    }
  }
  guard self.timeout is None || !self.options.is_empty() else {
    raise @mtc.InvalidInput("worker timeout requires --pyt or --tf")
  }
  if self.options.get("--pyt") is Some(path) {
    selected.push({ path, kind: Pyt, })
  }
  if self.options.get("--tf") is Some(path) {
    selected.push({ path, kind: Tf, })
  }
}

///|
async fn FrameworkArgs::torch(
  self : FrameworkArgs,
  path : String,
) -> @pyt.Options {
  let model : @pyt.Model = if path.to_lower().has_suffix(".py") {
    Python(path, self.options.get("--pyt-loader").unwrap_or("load_model"))
  } else {
    guard !self.options.contains("--pyt-loader") else {
      raise @mtc.InvalidInput("--pyt-loader needs a Python file")
    }
    if path.to_lower().has_suffix(".pt2") {
      Exported(path)
    } else {
      TorchScript(path)
    }
  }
  let inputs = if self.options.get("--pyt-input-metadata") is Some(file) {
    Some(@mtc.parse_metadata(@fs.read_text(file)))
  } else {
    None
  }
  @pyt.options(
    model,
    inputs?,
    outputs?=self.lists.get("--pyt-outputs"),
    device?=self.options.get("--pyt-device"),
    timeout_ms?=self.timeout,
  )
}

///|
async fn FrameworkArgs::tensorflow(
  self : FrameworkArgs,
  path : String,
) -> @tf.Options {
  let opts = self.options
  let kind = if opts.get("--tf-format") is Some(k) {
    k
  } else if opts.contains("--ckpt") {
    "checkpoint"
  } else if path.to_lower().has_suffix(".keras") ||
    path.to_lower().has_suffix(".h5") {
    "keras"
  } else if @fs.kind(path) == Directory {
    "saved-model"
  } else {
    "frozen"
  }
  guard (!opts.contains("--ckpt") || kind == "checkpoint") &&
    (!opts.contains("--tf-signature") || kind == "saved-model") else {
    raise @mtc.InvalidInput(
      "checkpoint or signature option conflicts with TensorFlow format",
    )
  }
  let model : @tf.Model = match kind {
    "frozen" => Frozen(path)
    "keras" => Keras(path)
    "checkpoint" => Checkpoint(path, opts.get("--ckpt"))
    "saved-model" =>
      SavedModel(path, opts.get("--tf-signature").unwrap_or("serving_default"))
    _ => raise @mtc.InvalidInput("unsupported TensorFlow format: \{kind}")
  }
  let threads = @string.parse_int(opts.get("--tf-threads").unwrap_or("1")) catch {
    _ => raise @mtc.InvalidInput("invalid --tf-threads")
  }
  @tf.options(
    model,
    inputs?=self.lists.get("--tf-inputs"),
    outputs?=self.lists.get("--tf-outputs"),
    device?=opts.get("--tf-device"),
    threads~,
    timeout_ms?=self.timeout,
    gpu_memory_fraction=finite_value(
      opts.get("--gpu-memory-fraction").unwrap_or("0.9"),
    ),
    allow_growth=opts.contains("--allow-growth"),
    use_xla=opts.contains("--xla"),
    optimize=opts.contains("--freeze-graph"),
    timeline_dir?=opts.get("--save-timeline"),
    save_pb?=opts.get("--save-pb"),
    tensorboard_dir?=opts.get("--save-tensorboard"),
  )
}

///|
async fn inspect_framework(args : ArrayView[String]) -> Int32 {
  let frameworks = FrameworkArgs::new()
  let mut target = None
  let mut json = false
  for i = 0; i < args.length(); i = i + 1 {
    let next = frameworks.consume(args, i)
    if next != i {
      continue next
    }
    match args[i] {
      "--save-input-metadata" if target is None &&
        i + 1 < args.length() &&
        !args[i + 1].has_prefix("-") => {
        target = Some(args[i + 1])
        continue i + 2
      }
      "--json" if !json => json = true
      arg =>
        raise @mtc.InvalidInput("invalid framework inspection option: \{arg}")
    }
  }
  let selected = []
  frameworks.append(selected)
  guard selected.length() == 1 else {
    raise @mtc.InvalidInput("inspect one framework model at a time")
  }
  guard !frameworks.options.contains("--save-timeline") else {
    raise @mtc.InvalidInput("use --save-timeline with run")
  }
  if target is Some(path) && @fs.exists(path) {
    raise @mtc.InvalidInput("metadata path already exists: \{path}")
  }
  let info = if selected[0].kind is Pyt {
    @pyt.inspect(frameworks.torch(selected[0].path))
  } else {
    @tf.inspect(frameworks.tensorflow(selected[0].path))
  }
  if target is Some(path) {
    let inputs = @mtc.parse_metadata(info.stringify())
    @fs.write_text(
      path,
      @json.to_json(inputs).stringify(indent=2) + "\n",
      create_mode=CreateNew,
    )
  }
  println(if json { info.stringify() } else { info.stringify(indent=2) })
  0
}

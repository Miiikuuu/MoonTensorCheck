// SPDX-License-Identifier: Apache-2.0

///|
let rtx_usage =
  #|Usage: moontensorcheck convert MODEL.onnx -o MODEL.rtx [--convert-to rtx]
  #|       moontensorcheck run MODEL.onnx [--onnxrt] --rtx [--save-engine MODEL.rtx]
  #|       moontensorcheck run MODEL.rtx [--optimization-profile N]
  #|       moontensorcheck inspect runtime --rtx [--json]
  #|       moontensorcheck inspect model --rtx FILE [--show layers] [--json]
  #|  --use-gpu                        Target the current GPU for compilation
  #|  --compute-capabilities 8.9 12.0  Target specific devices, excludes --use-gpu
  #|  --trt-min-shapes NAME:[D,...]    Profile input shapes or shape tensor values
  #|  --trt-opt-shapes NAME:[D,...]    Repeat groups for multiple profiles
  #|  --trt-max-shapes NAME:[D,...]    Missing groups use a supplied shape
  #|  --input-shapes NAME:[D,...]      Static profile when no ranges are given
  #|  --memory-pool-limit workspace:SIZE --tf32 --device N
  #|  --load-runtime-cache PATH --save-runtime-cache NEW_PATH
  #|  --rtx-specialization lazy|eager|none  Dynamic shape compilation policy
  #|  --rtx-timeout-ms N               Worker deadline per operation (default 120000)
  #|  Use only trusted engines and caches. See docs/RTX.md for SDK setup.

///|
fn rtx_path(path : String) -> Bool {
  path.to_lower().has_suffix(".rtx")
}

///|
priv struct RtxArgs {
  mut enabled : Bool
  mut use_gpu : Bool
  caps : Array[(Int32, Int32)]
  values : Map[String, String]
  mut timeout : Int32?
}

///|
fn RtxArgs::new() -> RtxArgs {
  { enabled: false, use_gpu: false, caps: [], values: {}, timeout: None, }
}

///|
fn RtxArgs::building(self : RtxArgs) -> Bool {
  self.use_gpu || !self.caps.is_empty()
}

///|
fn RtxArgs::is_empty(self : RtxArgs) -> Bool {
  !self.enabled &&
  !self.building() &&
  self.values.is_empty() &&
  self.timeout is None
}

///|
fn parse_sm(value : String) -> (Int32, Int32) raise @mtc.InputError {
  guard value.split_once(".") is Some((a, b)) &&
    !a.is_empty() &&
    a.length() <= 2 &&
    b.length() == 1 else {
    raise @mtc.InvalidInput(
      "expected compute capability MAJOR.MINOR, got \{value}",
    )
  }
  let (major, minor) = (@string.parse_int(a), @string.parse_int(b)) catch {
    _ => raise @mtc.InvalidInput("invalid compute capability: \{value}")
  }
  guard major > 0 && "\{major}.\{minor}" == value else {
    raise @mtc.InvalidInput("invalid compute capability: \{value}")
  }
  (major, minor)
}

///|
fn RtxArgs::consume(
  self : RtxArgs,
  args : ArrayView[String],
  i : Int32,
) -> Int32 raise @mtc.InputError {
  let key = args[i]
  match key {
    "--rtx" | "--tensorrt-rtx" => {
      guard !self.enabled else { raise @mtc.InvalidInput("duplicate --rtx") }
      self.enabled = true
      i + 1
    }
    "--use-gpu" => {
      guard !self.use_gpu else {
        raise @mtc.InvalidInput("duplicate --use-gpu")
      }
      self.use_gpu = true
      i + 1
    }
    "--compute-capabilities" => {
      let end = list_end(args, i + 1)
      guard end > i + 1 && self.caps.is_empty() else {
        raise @mtc.InvalidInput(
          "expected one --compute-capabilities MAJOR.MINOR...",
        )
      }
      for value in args[i + 1:end] {
        self.caps.push(parse_sm(value))
      }
      end
    }
    "--rtx-timeout-ms" => {
      self.timeout = Some(integer_option(args, i, self.timeout))
      i + 2
    }
    "--load-runtime-cache" | "--save-runtime-cache" | "--rtx-specialization" => {
      guard !self.values.contains(key) &&
        i + 1 < args.length() &&
        !args[i + 1].has_prefix("-") &&
        !args[i + 1].is_blank() else {
        raise @mtc.InvalidInput("expected one value for \{key}")
      }
      self.values[key] = args[i + 1]
      i + 2
    }
    _ => i
  }
}

///|
/// Only share options with the same meaning on both SDKs.
fn check_rtx_args(shared : TrtArgs) -> Unit raise @mtc.InputError {
  guard shared.flags.keys().all(s => s == "--tf32") &&
    shared.values
    .keys()
    .all(s => {
      s is ("--memory-pool-limit" | "--optimization-profile" | "--save-engine")
    }) &&
    shared.plugins.is_empty() &&
    shared.preview_features is None &&
    shared.tactic_sources is None &&
    shared.onnx_flags is None &&
    shared.python_plugins.is_empty() &&
    shared.mark_debug.is_empty() &&
    shared.output_options.is_empty() &&
    shared.io_options.is_empty() &&
    shared.precisions.is_empty() else {
    raise @mtc.InvalidInput(
      "unsupported TensorRT-RTX option, see convert --convert-to rtx --help",
    )
  }
}

///|
fn RtxArgs::builder(
  self : RtxArgs,
  shared : TrtArgs,
  shapes : Map[String, ReadOnlyArray[Int32]],
) -> @rtx.Config raise @mtc.InputError {
  let workspace = if shared.values.get("--memory-pool-limit") is Some(raw) {
    Some(workspace_bytes(raw))
  } else {
    None
  }
  @rtx.config(
    use_gpu=self.use_gpu,
    compute_capabilities=self.caps,
    profiles=shared.profiles(shapes),
    workspace?,
    tf32=shared.flags.contains("--tf32"),
  )
}

///|
fn RtxArgs::settings(
  self : RtxArgs,
  shared : TrtArgs,
  device : Int32?,
) -> @rtx.Options raise @mtc.InputError {
  let specialization = self.values.get("--rtx-specialization")
  @rtx.options(
    device?,
    profile?=shared.number("--optimization-profile"),
    timeout_ms?=self.timeout,
    load_cache?=self.values.get("--load-runtime-cache"),
    save_cache?=self.values.get("--save-runtime-cache"),
    specialization?,
  )
}

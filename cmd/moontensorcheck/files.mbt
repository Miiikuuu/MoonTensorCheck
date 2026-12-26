// SPDX-License-Identifier: Apache-2.0

///|
// Explicit tensor files bypass both JSON parsing and the iteration index.
// A directory may contain both model inputs and expected outputs. Keep
// TensorProto discovery separate from generic iteration directories.
fn binary_tensor_file(path : String) -> Bool {
  let lower = path.to_lower()
  lower.has_suffix(".npy") ||
  lower.has_suffix(".npz") ||
  lower.has_suffix(".pb")
}

///|
async fn load(path : String, name? : String) -> @mtc.Tensors {
  let lower = path.to_lower()
  try {
    if lower.has_suffix(".npy") {
      @mtc.load_npy(@fs.read_binary(path), name?)
    } else if lower.has_suffix(".npz") {
      @mtc.load_npz(@fs.read_binary(path))
    } else if lower.has_suffix(".pb") {
      let tensor = @onnx.load_tensor(@fs.read_binary(path), fallback_name?=name)
      @mtc.from_tensors([tensor.unpack()])
    } else {
      @mtc.parse(@fs.read_text(path))
    }
  } catch {
    @mtc.InvalidInput(reason) => raise @mtc.InvalidInput("\{path}: \{reason}")
    e => raise @mtc.InvalidInput("\{path}: \{e}")
  }
}

///|
/// Create a new tensor file. A misspelled extension must not silently
/// produce a different format, and existing output files are left alone.
async fn save(
  path : String,
  tensors : @mtc.Tensors,
  compressed~ : Bool = true,
) -> Unit {
  let lower = path.to_lower()
  if lower.has_suffix(".npy") || lower.has_suffix(".pb") {
    let items = tensors.tensors()
    guard items.length() == 1 else {
      raise @mtc.InvalidInput(
        "NPY and TensorProto store one tensor. Select an output with --name",
      )
    }
    let bytes = if lower.has_suffix(".pb") {
      @onnx.save_tensor(@mtc.PackedTensor::from_tensor(items[0]))
    } else {
      @mtc.save_npy(items[0])
    }
    @fs.write_binary(path, bytes, create_mode=CreateNew)
  } else if lower.has_suffix(".npz") {
    @fs.write_binary(
      path,
      @mtc.save_npz(tensors, compressed~),
      create_mode=CreateNew,
    )
  } else if lower.has_suffix(".json") {
    @fs.write_text(
      path,
      @json.to_json(tensors).stringify() + "\n",
      create_mode=CreateNew,
    )
  } else {
    raise @mtc.InvalidInput(
      "expected output file ending in .json, .npy, .npz or .pb",
    )
  }
}

///|
let convert_usage =
  #|Usage: moontensorcheck convert INPUT OUTPUT [--name NAME] [--store]
  #|       moontensorcheck convert MODEL.onnx -o OUTPUT.om (--soc-version SOC | --npu-id N [--chip-id N]) [--convert-to om]
  #|       moontensorcheck convert MODEL.onnx -o OUTPUT.onnx [--convert-to onnx]
  #|       moontensorcheck convert MODEL.onnx --convert-to onnx-like-trt-network -o VIEW.onnx
  #|       VIEW.onnx only describes the TensorRT network for visualization.
  #|       moontensorcheck convert --tf TRUSTED_MODEL -o OUTPUT.onnx [--opset N]
  #|       moontensorcheck convert --tf TRUSTED_MODEL -o OUTPUT.engine|OUTPUT.rtx
  #|  --tf-inputs NAME... --tf-outputs NAME...    Bind [ALIAS=]PORT for export
  #|  --no-tf2onnx-optimize         Skip TensorFlow and ONNX conversion optimizers
  #|  --opset N                     TensorFlow conversion opset, default 11
  #|  --external-data-dir DIR       Read existing data relative to DIR
  #|  --ignore-external-data        Keep weight references without reading external files
  #|  --do-shape-inference          Refresh ONNX graph metadata (--shape-inference)
  #|  --no-onnxruntime-shape-inference  Use Python onnx for static shape inference
  #|  --fold-constants [--partitioning basic|recursive]  Evaluate constant branches
  #|  --fp-to-fp16                  Convert eligible float32 operators, keep I/O types
  #|  --save-external-data [FILE]   Split large weights into a sibling file
  #|  --no-save-all-tensors-to-one-file  Use one numbered file per external weight
  #|  --external-data-size-threshold N  Default 1024 bytes, K/M/G allowed
  #|  Create a new .json, .npy, .npz or ONNX TensorProto .pb tensor file.
  #|  --name NAME  Name an NPY or anonymous TensorProto input, or select a named tensor.
  #|  --store      Write uncompressed NPZ members (default DEFLATE).

///|
async fn convert(args : ArrayView[String]) -> Int32 {
  if converts_om(args) {
    return convert_om(args)
  }
  if args.contains("--tf") {
    if args.contains("-h") || args.contains("--help") {
      println(convert_usage)
      return 0
    }
    let (tf_source, rest) = tf_export_args(args)
    if converts_rtx(rest[:]) {
      return rtx_command("convert", rest[:], tf_source~)
    }
    if converts_trt(rest[:]) {
      return convert_trt(rest[:], tf_source~)
    }
    return convert_graph(rest[:], tf_source~)
  }
  if converts_rtx(args) {
    return rtx_command("convert", args)
  }
  if converts_trt(args) {
    return convert_trt(args)
  }
  if !args.contains("-h") &&
    !args.contains("--help") &&
    (
      args.contains("--convert-to") ||
      (
        !args.contains("--name") &&
        args.any(s => s.to_lower().has_suffix(".onnx"))
      )
    ) {
    return convert_graph(args)
  }
  let mut name = None
  let mut compressed = true
  let paths = []
  for i = 0; i < args.length(); i = i + 1 {
    match args[i] {
      "-h" | "--help" => {
        println(convert_usage)
        return 0
      }
      "--store" => compressed = false
      "--name" => {
        guard name is None && i + 1 < args.length() else {
          raise @mtc.InvalidInput("expected one --name NAME")
        }
        name = Some(args[i + 1])
        continue i + 2
      }
      arg if arg.has_prefix("-") =>
        raise @mtc.InvalidInput("unknown convert option: \{arg}")
      path => paths.push(path)
    }
  }
  guard paths.length() == 2 else { raise @mtc.InvalidInput(convert_usage) }
  guard compressed || paths[1].to_lower().has_suffix(".npz") else {
    raise @mtc.InvalidInput("--store requires .npz output")
  }
  let inputs = load(paths[0], name?)
  let selected = match name {
    None => inputs
    Some(key) => {
      guard inputs.get(key) is Some(t) else {
        raise @mtc.InvalidInput("unknown tensor: \{key}")
      }
      @mtc.from_tensors([t])
    }
  }
  save(paths[1], selected, compressed~)
  0
}

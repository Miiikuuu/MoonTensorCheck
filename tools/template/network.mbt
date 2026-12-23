// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/template/subtool/trt_network.py. Keep the
// builder, parser, plugin libraries and logger alive for their consumers.

///|
/// Generate a TensorRT loader for a blank network or existing ONNX model.
pub fn trt_network(
  source? : String,
  plugins~ : ArrayView[String] = [],
  strongly_typed~ : Bool = false,
) -> String raise @mtc.InputError {
  if source is Some(path) {
    check_path(path)
  }
  for path in plugins {
    check_path(path)
  }
  let imports =
    #|import ctypes
    #|
    #|import tensorrt as trt
  let program =
    #|LOGGER = trt.Logger(trt.Logger.WARNING)
    #|LIBRARIES = {}
    #|
    #|
    #|def modify_network(builder, network, parser):
    #|    """Add layers, mark outputs or set precision constraints here."""
    #|    # Example: print([layer.name for layer in network])
    #|
    #|
    #|def load_network():
    #|    """Return the builder and network, plus a parser for an ONNX model."""
    #|    trt.init_libnvinfer_plugins(LOGGER, "")
    #|    for path in SETTINGS["plugins"]:
    #|        if path not in LIBRARIES:
    #|            LIBRARIES[path] = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    #|    builder = trt.Builder(LOGGER)
    #|    flags = 0
    #|    if SETTINGS["strongly_typed"]:
    #|        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    #|    network = builder.create_network(flags)
    #|    source = SETTINGS["source"]
    #|    parser = None
    #|    if source is not None:
    #|        parser = trt.OnnxParser(network, LOGGER)
    #|        if not parser.parse_from_file(source):
    #|            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
    #|            raise ValueError("\n".join(errors) or "Cannot parse ONNX model")
    #|    modify_network(builder, network, parser)
    #|    if parser is None:
    #|        return builder, network
    #|    return builder, network, parser
    #|
    #|
    #|if __name__ == "__main__":
    #|    objects = load_network()
    #|    print([layer.name for layer in objects[1]])
  script(
    {
      "source": if source is Some(name) {
        @json.to_json(name)
      } else {
        Json::null()
      },
      "plugins": @json.to_json(plugins.to_owned()),
      "strongly_typed": @json.to_json(strongly_typed),
    },
    imports,
    program,
  )
}

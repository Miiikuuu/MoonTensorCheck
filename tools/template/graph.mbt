// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/template/subtool/onnx_gs.py. Produce an
// importable, standalone script and write only to a fresh destination.

///|
/// Generate a Python entry point for editing and validating an ONNX graph.
/// The emitted file uses ONNX and ONNX GraphSurgeon directly.
pub fn onnx_gs(
  source : String,
  destination? : String,
  infer_shapes~ : Bool = false,
  cleanup~ : Bool = false,
  fold_constants~ : Bool = false,
) -> String raise @mtc.InputError {
  check_path(source)
  if destination is Some(out) {
    check_path(out)
    guard source != out else {
      raise @mtc.InvalidInput("the edited model must use a new destination")
    }
  }
  let imports =
    #|from pathlib import Path
    #|
    #|import onnx
    #|import onnx_graphsurgeon as gs
  let program =
    #|def transform(graph):
    #|    """Edit nodes, graph.inputs or graph.outputs here."""
    #|    # Example: print([node.op for node in graph.nodes])
    #|    if SETTINGS["fold_constants"]:
    #|        graph.toposort().fold_constants(error_ok=False)
    #|    if SETTINGS["cleanup"] or SETTINGS["fold_constants"]:
    #|        graph.cleanup().toposort()
    #|    return graph
    #|
    #|
    #|def main():
    #|    source = Path(SETTINGS["source"])
    #|    target = SETTINGS["destination"]
    #|    if target is None:
    #|        target = source.with_name(source.stem + "_updated" + source.suffix)
    #|    model = onnx.load(source)
    #|    if SETTINGS["infer_shapes"]:
    #|        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    #|    edited = gs.export_onnx(transform(gs.import_onnx(model)))
    #|    edited.ir_version = model.ir_version
    #|    onnx.checker.check_model(edited)
    #|    data = edited.SerializeToString()
    #|    with Path(target).open("xb") as stream:
    #|        stream.write(data)
    #|    return Path(target)
    #|
    #|
    #|if __name__ == "__main__":
    #|    print(main())
  script(
    {
      "source": @json.to_json(source),
      "destination": if destination is Some(name) {
        @json.to_json(name)
      } else {
        Json::null()
      },
      "infer_shapes": @json.to_json(infer_shapes),
      "cleanup": @json.to_json(cleanup),
      "fold_constants": @json.to_json(fold_constants),
    },
    imports,
    program,
  )
}

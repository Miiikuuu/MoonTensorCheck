// SPDX-License-Identifier: Apache-2.0

///|
/// Export an offline graph explorer. Model data is JSON in a non-executable
/// script. Escaping '<' keeps names from ending the script block. All model
/// values are inserted through textContent, never parsed as markup.
pub fn Model::visualize(self : Model) -> String {
  @graphview.render(@json.to_json(self.info), Onnx)
}

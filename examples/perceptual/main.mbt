// SPDX-License-Identifier: Apache-2.0

///|
async fn compare_frames() -> Unit {
  let folder = "target/perceptual/"
  let a = @mtc.load_npy(@fs.read_binary(folder + "reference.npy"))
  let b = @mtc.load_npy(@fs.read_binary(folder + "shifted.npy"))
  let scorer = @lpips.Scorer::new(File(folder + "alex.onnx"))
  defer scorer.close()
  let before = scorer.compare(a, a, threshold=0.0)
  let after = scorer.compare(a, b, threshold=0.05)
  let score = after.checks[0].metric.unwrap().value
  println("exact=\{before.passed} shifted=\{after.passed} lpips=\{score}")
  guard before.passed && !after.passed else {
    raise @mtc.InvalidInput("unexpected example verdict")
  }
}

///|
async fn main {
  compare_frames() catch {
    error => {
      @stdio.stderr.text.write("error: \{error}\n")
      @env.exit(2)
    }
  }
}

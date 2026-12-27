# MoonTensorCheck

[![CI](https://github.com/Miiikuuu/MoonTensorCheck/actions/workflows/ci.yml/badge.svg)](https://github.com/Miiikuuu/MoonTensorCheck/actions/workflows/ci.yml)
[![Mooncakes](https://img.shields.io/badge/Mooncakes-moon__tensor__check-blue)](https://mooncakes.io/docs/Miiikuuu/moon_tensor_check)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

[English](#english) · [简体中文](#简体中文) · [Run the three examples](docs/REVIEW.md#english) · [评审入口 · 一键复现三个场景](docs/REVIEW.md#简体中文)

## English

MoonTensorCheck compares two sets of model or operator outputs by tensor name. It reports the first failing output in reference order and shows which elements exceed your tolerances. Run the native CLI in CI or call the [MoonBit library](pkg.generated.mbti) from your project.

Read JSON, NPY, NPZ, ONNX TensorProto and in-memory tensors. The [v0.1 review baseline](CHANGELOG.md#010) uses JSON for file input. [Generate and replay inputs](docs/WORKFLOWS.md#generate-and-reuse-inputs) and export outputs from your own runtime. Offline comparison requires no Python, CANN, CUDA or TensorRT.

[Quick start](#quick-start) · [Three examples](#three-reproducible-examples) · [Model tools](#model-tools) · [MoonBit API](#use-the-moonbit-library) · [Benchmarks](benchmarks/README.md#english)

[Workflows](docs/WORKFLOWS.md#english) · [Migration status](docs/MIGRATION.md#english) · [Polygraphy commands and limits](docs/POLYGRAPHY_COVERAGE.md#english) · [Contributing](CONTRIBUTING.md) · [Architecture and source map](docs/PORTING.md)

### Quick start

The [Linux release](https://github.com/Miiikuuu/MoonTensorCheck/releases/latest) includes an x86-64 or ARM64 CLI. See [library integrations](examples/integrations/README.md#english) to check a model export, a reloaded booster, image preprocessing or a MoonBit matrix calculation.

Install the [MoonBit toolchain](https://www.moonbitlang.com/download) with `moonc v1.0.0-rc3` or newer and a C compiler. To use the [Mooncakes module](https://mooncakes.io/docs/Miiikuuu/moon_tensor_check) in another project, run `moon add Miiikuuu/moon_tensor_check` there and try the [tested library example](README.mbt.md).

To reproduce the CLI checks from source, run the following commands. If you have already cloned this repository, start in its root directory and skip the first two lines.

```sh
git clone https://github.com/Miiikuuu/MoonTensorCheck.git
cd MoonTensorCheck
moon run cmd/moontensorcheck -- examples/regression/reference.json examples/regression/pass.json
```

The last line should read `PASS`. Supply the reference file first and the actual output second. Use `--json` to write the full report to stdout or `--help` to list the options.

| Exit code | Meaning |
| --- | --- |
| `0` | All tensors passed. |
| `1` | A comparison or single-file validation failed. |
| `2` | Invalid arguments, an unreadable file, or malformed input. See stderr for details. |

### Three reproducible examples

[Run all three examples](docs/REVIEW.md#english) with `bash examples/review.sh` or use the individual commands below. Each command demonstrates a failure and should exit with code `1`. The repository includes all input files. See [generate.py](examples/generate.py) for the calculations behind them.

#### 1. Locate a single error in a matrix product

An operator developer compares two 2 × 3 products computed from the same input matrices. The example adds 0.004 to the last element of the candidate output.

```sh
moon run cmd/moontensorcheck -- examples/matmul/reference.json examples/matmul/actual.json --atol 0.001 --rtol 0
```

The report shows `mismatches=1/6`. The zero-based index `[1,2]` points to the second row and third column, where the reference is 1 and the actual value is 1.004.

#### 2. Find the first FP16 layer outside tolerance

An inference engineer processes the same 2 × 2 grayscale image in FP32 and FP16, saving the outputs of normalization, a 1 × 1 convolution, and average pooling in execution order.

```sh
moon run cmd/moontensorcheck -- examples/layers/fp32.json examples/layers/fp16.json --atol 0.001 --rtol 0
```

`normalize` passes. The first failure is `conv`, where one of four elements exceeds tolerance. The maximum absolute error is about 0.005209 at `[0,0]`. The later `pool` layer also fails, so start by inspecting the convolution and its inputs.

#### 3. Catch regressions in CI

A maintainer saves a fixed sample’s outputs as `reference.json` and compares each new build against that baseline. The quick start uses `pass.json`, which lists the same tensors in a different order. Switch to the failing sample to verify that CI catches regressions.

```sh
moon run cmd/moontensorcheck -- examples/regression/reference.json examples/regression/fail.json --json
```

The report lists a shape change in `features`, out-of-tolerance values in `scores`, a missing `label`, and an unexpected `debug` output. In your own [CI workflow](.github/workflows/ci.yml), replace the second path with the new output file and propagate the CLI exit code.

### Model tools

The comparison library runs independently. Each guide lists the optional dependencies for its examples.

| Task | Guides |
| --- | --- |
| Exchange ONNX test data | [Single tensors](docs/TENSORPROTO.md#english), [import](docs/TENSORPROTO.md#import-a-model-test-directory), [export](docs/TENSORPROTO.md#export-an-onnx-test-directory) and [MNIST results](docs/TENSORPROTO.md#verify-the-mnist-run) |
| Use an existing preprocessing script | [`--data-loader-script FILE.py[:FUNC]` and the MoonBit loader](docs/INPUT_SCRIPTS.md#english) |
| Check a prediction, save confidence drift and adjust thresholds offline | [Python callbacks and Polygraphy scores](docs/OUTPUT_SCRIPTS.md#save-and-recheck-scores) |
| Locate a numerical error | [Explore heatmaps and error scatter plots](docs/ERROR_PLOTS.md#english) · [MNIST example](docs/ERROR_PLOTS.md#inspect-the-mnist-regression) |
| Check a real model regression | [Apply a local patch to ONNX Runtime and check all ten MNIST scores](examples/integrations/onnxruntime-mnist/README.md#english) |
| Check a library migration | [scikit-learn, XGBoost, SciPy, OpenCV DNN and Luna Flow](examples/integrations/README.md#english) |
| Share a reproducible run | [`run --gen-script replay.py`](docs/TEMPLATES.md#replay-a-run-command) · [Editable Python entry point](tools/template/run.mbt) |
| Export model inputs as `.bin` files | [`run --save-input-blob DIR`](docs/BACKENDS.md#capture-input-bytes) · [Read and write raw tensors in MoonBit](storage.mbt) |
| Compare the same inputs across runtimes | [ONNX Runtime on CPU and GPU](docs/BACKENDS.md#english) · [PyTorch and TensorFlow](docs/FRAMEWORKS.md#english) · [LPIPS image scores](docs/PERCEPTUAL.md#english) |
| Set the execution order within one ONNX Runtime session | [Provider priority, graph optimization and CANN](docs/BACKENDS.md#provider-priority) |
| Compare several logical devices | [Per-runner device IDs, CANN and CUDA probes, offline replay](docs/DEVICES.md#english) |
| Inspect and modify ONNX models | [Trace outputs, extract subgraphs and fold constants](docs/GRAPH.md#english) · [Limit data-dependent sizes](docs/GRAPH.md#limit-data-dependent-sizes) · [Reproduce and reduce failures](docs/DEBUG.md#english) |
| Work with external weights | [Split, repack and edit ONNX graphs with missing weight files](docs/GRAPH.md#split-and-repack-an-onnx-model) |
| Fold independent constant branches | [Isolate evaluation failures](docs/GRAPH.md#isolate-constant-evaluation-failures) · [Compare CLI performance](benchmarks/README.md#partitioned-constant-folding) |
| Infer tensor shapes | [Keep symbolic axes with ONNX](docs/GRAPH.md#infer-shapes-with-onnx) · [Probe one sample or cut points](docs/GRAPH.md#infer-shapes-from-one-sample) · [Reproduce an Iris export](examples/integrations/README.md#english) |
| Run on Huawei Ascend | [Compile ONNX to OM and compare NPU with CPU](docs/ASCEND.md#english) · [Check A3 and 950 targets offline](docs/ASCEND.md#check-an-a3-or-950-target) · [Run five dynamic batches](examples/ascend/smoke.sh) · [Replay 910B4, A3 and 950PR results offline](docs/ASCEND.md#replay-mnist-without-an-npu) |
| Build and run engines | [TensorRT profiles and tactic replay](docs/TENSORRT.md#english) · [ONNX parser](docs/TENSORRT.md#onnx-parser-flags) · [Builder controls](docs/TENSORRT.md#builder-controls) · [Offline TensorRT-RTX builds and runtime caches](docs/RTX.md#english) · [Packed GPU example](examples/trt) |
| Inspect TensorRT networks | [Trace an engine offline](docs/TRT_VIEWER.md#english) · [View a parsed network](docs/NETWORK.md#english) · [Compare intermediate outputs](docs/NETWORK.md#select-intermediate-tensorrt-outputs) · [I/O types and formats](docs/TRT_IO.md#english) · [Channel layouts](docs/TRT_IO.md#run-channel-layouts) |
| Manage memory and transfers | [Streamed engine loading](docs/TENSORRT.md#streaming-engine-files) · [Activation and weight budgets](docs/TRT_MEMORY.md#english) · [CUDA arrays and streams](docs/CUDA.md#english) |
| Diagnose precision loss | [Calibrate INT8](docs/CALIBRATION.md#english) · [Repeat builds and isolate layers](docs/ENGINE_DEBUG.md#english) · [Capture debug tensors](docs/TRT_DIAGNOSTICS.md#english) · [Layer statistics](docs/TRT_TENSOR_INFO.md#english) |
| Develop custom operators | [CPU references](docs/PLUGINREF.md#english) · [Match, replace and tune subgraphs](docs/PLUGINS.md#english) · [TensorRT Python plugins](docs/PYTHON_PLUGINS.md#english) |
| Adapt a model for deployment | [TensorFlow to ONNX or an engine](docs/FRAMEWORKS.md#convert-tensorflow-to-onnx) · [Graph and builder templates](docs/TEMPLATES.md#english) · [Attention and MLP sharding with two simulated CPU ranks](docs/SHARD.md#english) |

### Per-output tolerances

Reuse the FP16 example with separate bounds for two outputs. This command exits with `0`. The global bounds still apply to `normalize`.

```sh
moon run cmd/moontensorcheck -- examples/layers/fp32.json examples/layers/fp16.json --atol 0.001 conv:0.006 --rtol 0 pool:0.0002 --json
```

Use a default, named overrides or both. The final colon is the separator, so `--atol scores:0:0.01` sets the bound for `scores:0`. The same syntax works with `--check-error-stat`, `--error-quantile`, `--index-tolerance` and `--threshold`. For example, `--check-error-stat max scores:0:quantile --error-quantile scores:0:0.95` checks the 95th percentile for that output and the maximum for the rest.

`--abs-tol`, `--rel-tol` and `--infinities-compare-equal` are aliases for `--atol`, `--rtol` and `--equal-inf`. **Operand order matters.** MoonTensorCheck divides relative errors by the first (reference) operand. Polygraphy's simple comparison uses the second. [Differential tests](tests/test_tolerances.py) pass the same reference to each.

Repeat `--atol-for NAME N` or `--rtol-for NAME N` for different reference names. Each bound falls back independently. Names are exact and case-sensitive. Duplicate settings for the same bound and name, unknown names and negative or nonfinite tolerances are input errors (exit `2`). Only explicitly configured checks add the effective `atol` and `rtol` to the report.

### Choose an error statistic

The default `--check-error-stat elemwise` preserves the original report. With `max`, `mean`, `median` or `quantile`, the comparator reduces absolute and relative errors separately for each output. The output passes if either statistic is at or below its effective tolerance. Each output inherits the global mode and tolerances unless you override them.

```sh
moon run cmd/moontensorcheck -- examples/statistics/reference.json examples/statistics/actual.json --atol 0.5 --rtol 0.02 --atol-for spike 1 --check-error-stat quantile --error-quantile 0.75 --json
```

This example exits with `1`. For `spike`, errors of 0, 0, 0 and 4 give a linearly interpolated 75th percentile of 1. It passes at equality despite one elementwise mismatch. Each element of `mixed` passes a different bound, but its absolute and relative 75th percentiles (1.625 and 0.38) both exceed their limits. Thus `first_failure` is `mixed`.

| Mode | `spike` absolute statistic | First failing output |
| --- | --- | --- |
| `elemwise` | per element | `spike` |
| `max` | 4 | `spike` |
| `mean` | 1 | `mixed` |
| `median` | 0 | `mixed` |
| `quantile` at 0.75 | 1 | `mixed` |

Read `status` and `stats.decision` for the aggregate verdict and values. The mismatch count, ratio, samples and diagnostic maxima always describe individual elements. Mean uses float32 accumulation. Median and quantile keep at most 65,536 candidate differences per channel and select exact ranks. See [special values and empty tensors](docs/PORTING.md#aggregate-decisions) before choosing a mode.

To tolerate an outlier only in `spike`, choose its 75th percentile while keeping `mixed` elementwise. The same data now passes (exit `0`). The report still identifies the outlier at index `[3]`.

```sh
moon run cmd/moontensorcheck -- examples/statistics/reference.json examples/statistics/actual.json --atol 0.5 --rtol 0.02 --atol-for spike 1 --check-error-stat-for spike quantile --error-quantile-for spike 0.75 --json
```

Repeat `--check-error-stat-for NAME MODE` for different outputs. Quantile outputs use `--error-quantile Q` (inclusive range 0–1, default 0.99) unless `--error-quantile-for NAME Q` overrides it. A named quantile requires that output to use quantile mode. Unknown names, duplicate settings for the same option and name, and unused quantile settings for other modes are input errors.

### Compare whole tensors

Use cosine similarity to check direction, or L2 to limit the total change. The first command passes. The second fails only on `conv`, whose L2 distance is about 0.00523.

```sh
moon run cmd/moontensorcheck -- examples/layers/fp32.json examples/layers/fp16.json --metric cosine --json
moon run cmd/moontensorcheck -- examples/layers/fp32.json examples/layers/fp16.json --metric l2 --threshold 0.006 --threshold-for conv 0.005
```

Use `@mtc.compare_metric(reference, actual, metric="snr", threshold=20)` for the same check in memory. L2 has a maximum of 1e-5 by default. Cosine, PSNR and SNR have minimums of 0.997, 30 dB and 20 dB. Pass the reference first. Each matched pair reports a score, threshold and verdict in `checks[].metric`. These [metrics](docs/PORTING.md#scalar-metrics) have their own thresholds, so omit elementwise options such as `--atol`.

### Check classification ranks

The first two predictions swap places in batch zero. Strict Top-3 comparison fails on `logits`, then allowing a displacement of one rank passes.

```sh
moon run cmd/moontensorcheck -- examples/ranking/reference.json examples/ranking/actual.json --top-k 3
moon run cmd/moontensorcheck -- examples/ranking/reference.json examples/ranking/actual.json --top-k 3 --index-tolerance 1 --json
```

To export the indices as a tensor document, run `moon run cmd/moontensorcheck -- --top-k 3 examples/ranking/reference.json`. Pass two index files with `--indices` to compare saved ranks. Top-K is stable and accepts `--axis` (default −1). As in Polygraphy, comparisons use final-axis rows and skip the last N reference positions for tolerance N. Request K + N results to check K positions. See [ranking details](docs/PORTING.md#ranking).

### Compare multiple runners and iterations

The [run document](examples/runs/three.json) has three runners, each with three samples. The first command compares adjacent runners in sample order and stops on the first failure, `scores` for runners 1 and 2 on sample 0. The second selects runners 0 and 1. Two samples match and one fails, but the mean L2 distance is 0.0833 and passes the 0.1 limit.

```sh
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --metric l2 --threshold 0.1 --fail-fast --json
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --metric l2 --threshold 0.1 --check-average
```

For two separate exports, [`run --load-outputs baseline.json candidate.json`](docs/WORKFLOWS.md#compare-separate-result-files) compares runners at the same sample index. You can mix a file and an iteration directory. No model is required.

Use `--runs` with a [directory of saved iterations](docs/WORKFLOWS.md#compare-a-directory-of-saved-iterations) or [read a large JSON run in batches](docs/INDEXED_RUNS.md#english). [Save scores](docs/WORKFLOWS.md#change-thresholds-without-loading-tensors) to change thresholds later. Repeat `--pair I J` to choose other zero-based pairs. Use `--runs FILE --validate` for NaN checks on every sample. In MoonBit, call `@mtc.parse_runs` or `@mtc.from_runs`, then `@mtc.compare_accuracy`, `@mtc.postprocess` or `@mtc.validate_runs`. See [run format and aggregation](docs/PORTING.md#run-results).

Use [`--compare simple distance_metrics`](docs/MULTI_COMPARE.md#english) to check tolerances, L2 distance and cosine similarity in one run. Save the scores and change thresholds [with a Python script](docs/OUTPUT_SCRIPTS.md#reuse-a-threshold-rule) or `@mtc.reevaluate_with_thresholds` without loading the model. For live runs, `@mtc.compare_many` and `@mtc.multi_accuracy_stream` accept named callbacks.

Add [`--validate --compare simple l2`](docs/MULTI_COMPARE.md#check-finite-values-and-accuracy-together) to check for NaN and infinity across every runner while comparing selected pairs. The JSON report gives separate `validation` and `accuracy` results.

To compare the winning class for one output, use [`--postprocess scores:top-1`](docs/MULTI_COMPARE.md#postprocess-runner-outputs). All criteria then receive class indices for `scores` and the original values for other outputs.

Use [`run --use-subprocess`](docs/BACKENDS.md#isolate-model-processes) to release backend resources between models. Add `--subprocess-timeout 30` to allow 30 seconds per runner.

### Read and write NumPy files

Compare `.npy` or `.npz` files directly, or mix formats when tensor names agree. This example creates two new files in the current directory. Choose unused filenames. The converter never overwrites a file.

```sh
moon run cmd/moontensorcheck -- convert examples/ranking/reference.json scores.npz
moon run cmd/moontensorcheck -- examples/ranking/reference.json scores.npz
moon run cmd/moontensorcheck -- convert scores.npz logits.npy --name logits
moon run cmd/moontensorcheck -- --validate logits.npy --json
```

A standalone NPY uses the name `array`. Use `convert --name` to name it or to select an output from a tensor set. NPZ preserves member names and uses DEFLATE unless you pass `--store`. See [supported dtypes and limits](docs/PORTING.md#numpy-arrays).

### Exchange results with Polygraphy

Use a NumPy-backed Polygraphy `RunResults` file directly with `--runs`. To try the workflow without a model, write the bundled example in that format, inspect it, compare adjacent runners and extract one sample.

```sh
moon run cmd/moontensorcheck -- data convert examples/runs/three.json --polygraphy -o saved.json
moon run cmd/moontensorcheck -- inspect data saved.json --all --histogram --num-items 3 --json
moon run cmd/moontensorcheck -- --runs saved.json --metric cosine --threshold 0.99 --json
moon run cmd/moontensorcheck -- data convert saved.json --runner 1 --iteration 1 -o sample.npz
```

Use `inspect data` to [review input batches or saved accuracy results](docs/WORKFLOWS.md#inspect-inputs-and-saved-scores) without running a model. Add `--all` to see which iterations missed their thresholds. For [large input lists](docs/INDEXED_RUNS.md#replay-a-single-file-of-inputs), the native CLI reads batches directly from the original file.

Use `data concat` to append iterations, `data join` to put runners side by side and `data merge` to combine named tensors within each iteration. See the [data commands](docs/PORTING.md#data-commands) for input formats and collision handling.

### Validate one file

```sh
moon run cmd/moontensorcheck -- --validate examples/validation/outputs.json
moon run cmd/moontensorcheck -- --validate examples/validation/outputs.json --check-inf --json
```

Both examples exit with `1`. The default NaN check first fails on `loss`. With `--check-inf`, all elements must be finite, so the earlier `scores` fails on positive infinity. As in Polygraphy 0.53.6 this also rejects NaN even with `--no-check-nan`. Using `--no-check-nan` alone gives a counts-only report and exits with `0` for valid input.

Each check reports `nan_count` and `inf_count` regardless of enabled checks, the number of rejected elements (`invalid`), and up to ten failing coordinates and values. Validation takes one file and no comparison flags.

### Input format

Each UTF-8 JSON file contains a nonempty `tensors` array. List reference tensors in execution order. The actual file may use any order.

```json
{
  "tensors": [
    {"name": "scores", "dtype": "float32", "shape": [1, 3], "data": [0.1, 0.2, 0.7]},
    {"name": "loss", "dtype": "float64", "shape": [], "data": [0.03]}
  ]
}
```

- `name` must be unique and nonblank. Names are case-sensitive. The parser rejects duplicate JSON keys and duplicate tensor names.
- `shape` is an array of nonnegative integers. Flatten the data in row-major order. Its length must equal the product of the dimensions. A scalar `[]` has one value. A shape with any dimension of size zero has no values. By default, shapes must match dimension by dimension. [Match renamed or transposed outputs](docs/MATCHING.md#english) only after checking their meaning.
- `dtype` accepts `float16`, `bfloat16`, `float32`, `float64`, `bool` (0 or 1) and signed or unsigned 8/16/32/64-bit integers (`int8` through `uint64`). Integers must fit their type and the safe range ±(2⁵³ − 1). Export the values as computed. MoonTensorCheck compares them as `Double`, allowing different source precisions.
- `data` contains finite JSON numbers. Encode special values as the strings `"NaN"`, `"Inf"`, or `"-Inf"`. The parser also accepts `"+Inf"`, `"Infinity"`, and `"-Infinity"`.

### Comparison rules and reports

`--atol` and `--rtol` both default to `1e-5` and must be finite and nonnegative. As in Polygraphy’s elementwise mode, a value passes if either error is at or below its tolerance.

```text
abs_diff = |actual - reference|
rel_diff = abs_diff / (reference == 0 ? 2.220446049250313e-16 : |reference|)
pass     = abs_diff <= atol OR rel_diff <= rtol
```

In elementwise mode, NaN always fails. Infinities fail by default. With `--equal-inf`, infinities of the same sign have zero error. Empty tensors of the same shape pass with a mismatch ratio of 0.

The JSON report lists `checks` in reference order, followed by unexpected outputs. On failure, `first_failure` names the first failing tensor. Error-statistic comparisons include `stats` only for compatible shapes. `alignment` records any matched alias or shape adjustment. Scalar metrics and ranking checks use `metric` and `indices` respectively.

| Field | Meaning |
| --- | --- |
| `status` | `pass`, `mismatch`, `missing`, `unexpected`, or `shape_mismatch` |
| `stats.decision` | Aggregate modes only. Records the statistic, optional quantile, absolute and relative errors, and verdict. |
| `count` / `mismatches` / `mismatch_ratio` | Total elements, failing elements, and the fraction that failed |
| `max_abs_diff` / `max_abs_index` / `max_rel_diff` | Maximum absolute error, its first location, and maximum relative error across all elements. Maxima ignore NaN and are omitted when no values qualify. |
| `nan_pairs` / `inf_pairs` | Separate counts of element pairs with NaN or infinity on either side |
| `samples` | Indices, values, and errors for the first 10 mismatches. Statistics cover every element. |

The report encodes nonfinite values as strings. Pair comparison loads both files into memory. For large models, export and compare layers in batches.

### Use the MoonBit library

`moon add Miiikuuu/moon_tensor_check` selects the released module. Compare its version with the development checkout using `moon view Miiikuuu/moon_tensor_check`. For 0.57.0, see the [correction to the tolerance example](https://github.com/Miiikuuu/MoonTensorCheck/issues/18).

To use a local checkout, place `MoonTensorCheck` and your existing `consumer` project in the same parent directory. From that directory, run `moon work init MoonTensorCheck consumer`. If you already have a workspace, run `moon work use MoonTensorCheck` instead.

For this local workspace, add `"Miiikuuu/moon_tensor_check@0.59.0"` to the `import` list in `consumer/moon.mod`. Import the library in the calling package’s `moon.pkg`.

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
}
```

The following function takes two JSON strings. It returns `false` for a failed comparison and raises `InputError` for invalid input.

```moonbit
pub fn check(baseline : String, candidate : String) -> Bool raise @mtc.InputError {
  let result = @mtc.compare(
    @mtc.parse(baseline),
    @mtc.parse(candidate),
    atol=0.001,
    rtol=0.0,
  )
  result.passed
}
```

If your tensors are already in memory, use `from_tensors` with read-only arrays. It applies the same validation as the JSON reader. Here `scores` fails at index `[1]` with an absolute error of 0.5.

```moonbit
pub fn compare_in_memory() -> @mtc.Report raise @mtc.InputError {
  let baseline : @mtc.Tensor = {
    name: "scores",
    shape: [2],
    dtype: "float32",
    data: [1.0, 2.0],
  }
  let candidate = { ..baseline, data: [1.0, 2.5] }
  @mtc.compare(@mtc.from_tensors([baseline]), @mtc.from_tensors([candidate]))
}
```

To require finite values before comparing the layer outputs, combine both APIs. The original `compare` signature remains unchanged.

```moonbit
pub fn check_layers(reference : @mtc.Tensors, actual : @mtc.Tensors) -> Bool raise @mtc.InputError {
  let validation = @mtc.validate(actual, check_inf=true)
  if !validation.passed { return false }
  @mtc.compare_named(
    reference, actual, atol=0.001, rtol=0.0,
    atol_by_name={"conv": 0.006},
    rtol_by_name={"pool": 0.0002},
  ).passed
}
```

Use `compare_stat` for the global percentile check. To apply it only to `spike`, replace the two global statistic arguments with `check_error_stat_by_name={"spike": "quantile"}` and `error_quantile_by_name={"spike": 0.75}`.

```moonbit
pub fn compare_p75(reference : @mtc.Tensors, actual : @mtc.Tensors) -> @mtc.Report raise @mtc.InputError {
  @mtc.compare_stat(
    reference, actual,
    check_error_stat="quantile", error_quantile=0.75,
    atol=0.5, rtol=0.02, atol_by_name={"spike": 1.0},
  )
}
```

### Development and testing

The JavaScript tests require Node.js. The CLI checks use only the Python standard library.

```sh
moon fmt --check
moon check --deny-warn
moon test
moon test --release
moon test --target wasm-gc
moon test --target js
moon build --release
python3 tests/test_cli.py
```

On Linux, run `python3 tests/verify_package.py --install-cli` to [test an isolated installation](docs/REVIEW.md#verify-the-package). The check uses a temporary directory and needs no registry credentials.

To regenerate the example data and run the [Polygraphy comparison tests](tests/test_polygraphy.py) on Linux, use Python 3.14. These Python dependencies are only needed for development and verification.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r tests/requirements.txt
.venv/bin/python examples/generate.py
git diff --exit-code -- examples
.venv/bin/python -m unittest discover -s tests -v
```

The tests convert both inputs to float64 and call Polygraphy’s `SimpleCompareFunc` with the actual values first and the reference second. They check the overall verdict and available maximum errors, then compare each element separately to verify mismatch counts and indices. Independent tests cover strict name matching, exit codes, and input validation.

### Benchmark against Polygraphy

See [joint validation and scoring](benchmarks/README.md#validation-with-four-criteria) for the time and memory cost of replaying two saved runners. [In-memory validation](benchmarks/README.md#finite-value-scan) isolates the finite-value scan.

With the test dependencies installed, run the same data through both libraries. The [benchmark guide](benchmarks/README.md#english) explains the measurement boundaries, results and how to compare two revisions. The JSON row includes a Python adapter for the MoonTensorCheck format.

```sh
.venv/bin/python benchmarks/run.py --output target/benchmark.json
```

### Attribution and license

See [third-party notices](NOTICE) and the [porting guide](docs/PORTING.md).

MoonTensorCheck is licensed under [Apache-2.0](LICENSE). The [comparison logic](comparator/compare.mbt) adapts NVIDIA’s [Polygraphy tensor comparator](https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py) and retains the upstream copyright and license notices. The two [ONNX Runtime headers](vendor/onnxruntime) retain their [MIT license](vendor/onnxruntime/LICENSE). See also the [project overview in Chinese](项目简介.md).

---

## 简体中文

用 MoonBit 比较两份模型或算子输出，按名称匹配张量，按参考文件顺序定位首个失败输出和超差元素。可作为原生 CLI 在 CI 中使用，也可以从 MoonBit 项目调用[库接口](pkg.generated.mbti)。

支持 JSON、NPY、NPZ、ONNX TensorProto 和内存张量。[v0.1 初审版本](CHANGELOG.md#010)保持 JSON 文件输入。可先[生成并复用输入](docs/WORKFLOWS.md#生成并复用输入)，用自己的推理环境导出结果。离线比对无需 Python、CANN、CUDA 或 TensorRT。

[快速开始](#快速开始) · [三个场景](#三个可复现的场景) · [模型工具](#模型工具) · [MoonBit 接口](#从-moonbit-调用) · [性能基准](benchmarks/README.md#简体中文)

[使用示例](docs/WORKFLOWS.md#简体中文) · [迁移进度](docs/MIGRATION.md#简体中文) · [Polygraphy 命令和支持范围](docs/POLYGRAPHY_COVERAGE.md#简体中文) · [贡献指南](CONTRIBUTING.md#简体中文) · [模块结构与源码映射](docs/PORTING.md)

### 快速开始

[Linux 发布包](https://github.com/Miiikuuu/MoonTensorCheck/releases/latest)提供 x86-64 和 ARM64 版 CLI。可用[真实库接入示例](examples/integrations/README.md#简体中文)核对模型导出、树模型重载、图像预处理或 MoonBit 矩阵运算。

安装 [MoonBit 工具链](https://www.moonbitlang.com/download)（`moonc v1.0.0-rc3` 或更新版本）和 C 编译器。在其他项目中使用 [Mooncakes 模块](https://mooncakes.io/docs/Miiikuuu/moon_tensor_check)时，可直接执行 `moon add Miiikuuu/moon_tensor_check`，再运行[经过测试的库示例](README.mbt.md)。

用下面的命令从源码复现 CLI 校验。已克隆仓库时，在仓库根目录跳过前两行。

```sh
git clone https://github.com/Miiikuuu/MoonTensorCheck.git
cd MoonTensorCheck
moon run cmd/moontensorcheck -- examples/regression/reference.json examples/regression/pass.json
```

最后一行应为 `PASS`。第一个文件是基准，第二个是待测结果。加 `--json` 可将完整报告写入标准输出，`--help` 显示参数。

| 退出码 | 含义 |
| --- | --- |
| `0` | 所有张量通过 |
| `1` | 张量比较或单文件校验未通过 |
| `2` | 参数、文件或数据格式无效，错误写入标准错误 |

### 三个可复现的场景

运行 `bash examples/review.sh` 可[一次验证三个场景](docs/REVIEW.md#简体中文)，也可以逐条执行以下命令。三个命令均演示失败，预期退出码为 `1`。输入文件已随仓库提供，可通过 [generate.py](examples/generate.py) 查看计算过程。

#### 1. 定位矩阵乘法的单点错误

算子开发者用同一对矩阵计算两份 2 × 3 的乘积。示例在待测结果的最后一个元素注入了 0.004 的偏差。

```sh
moon run cmd/moontensorcheck -- examples/matmul/reference.json examples/matmul/actual.json --atol 0.001 --rtol 0
```

报告显示 `mismatches=1/6`。从零开始的坐标 `[1,2]` 对应第 2 行第 3 列，参考值为 1，实测值为 1.004。

#### 2. 找到 FP16 首个超差层

推理工程师用同一张 2 × 2 灰度图分别运行 FP32 和 FP16 计算，依次导出归一化、1 × 1 卷积和平均池化结果。

```sh
moon run cmd/moontensorcheck -- examples/layers/fp32.json examples/layers/fp16.json --atol 0.001 --rtol 0
```

`normalize` 通过，`conv` 首先超差，4 个元素中有 1 个超差，最大绝对误差约为 0.005209，位置为 `[0,0]`。`pool` 也超差，因此应先检查卷积层及其输入。

#### 3. 在 CI 中拦截回归

维护者将固定样本的输出保存为 `reference.json`，每次构建后用新输出进行比较。快速开始中的 `pass.json` 调整了张量顺序，依然通过。将待测文件换为失败样例即可检查 CI 的拦截行为。

```sh
moon run cmd/moontensorcheck -- examples/regression/reference.json examples/regression/fail.json --json
```

报告依次列出 `features` 形状变化、`scores` 数值超差、`label` 缺失以及新增的 `debug`。在自己的 CI 中将第二个路径替换为实际输出，并保留命令退出码。参见 [CI 配置](.github/workflows/ci.yml)。

### 模型工具

比较库可以独立使用。各指南列出了运行示例所需的可选依赖。

| 任务 | 指南 |
| --- | --- |
| 交换 ONNX 测试数据 | [单个张量](docs/TENSORPROTO.md#简体中文)、[导入](docs/TENSORPROTO.md#导入模型测试目录)、[导出](docs/TENSORPROTO.md#导出-onnx-测试目录)与 [MNIST 接入结果](docs/TENSORPROTO.md#复核-mnist-接入结果) |
| 复用已有的预处理脚本 | [`--data-loader-script FILE.py[:FUNC]` 与 MoonBit 接口](docs/INPUT_SCRIPTS.md#简体中文) |
| 检查预测类别、保存置信度偏差并离线调整阈值 | [Python 回调与 Polygraphy 评分](docs/OUTPUT_SCRIPTS.md#保存评分并复查) |
| 定位误差 | [生成热力图和误差散点图](docs/ERROR_PLOTS.md#简体中文) · [MNIST 示例](docs/ERROR_PLOTS.md#查看-mnist-回归样本) |
| 接入真实模型回归测试 | [在 ONNX Runtime 本地副本中核对 MNIST 的十个分类分数](examples/integrations/onnxruntime-mnist/README.md#简体中文) |
| 验证库迁移 | [scikit-learn、XGBoost、SciPy、OpenCV DNN 与 Luna Flow](examples/integrations/README.md#简体中文) |
| 分享可复现的运行命令 | [`run --gen-script replay.py`](docs/TEMPLATES.md#回放运行命令) · [可编辑的 Python 入口](tools/template/run.mbt) |
| 按轮导出模型输入为 `.bin` 文件 | [`run --save-input-blob DIR`](docs/BACKENDS.md#导出原始输入字节) · [用 MoonBit 读写原始张量](storage.mbt) |
| 用相同输入对照不同推理环境 | [ONNX Runtime 的 CPU 和 GPU 推理](docs/BACKENDS.md#简体中文) · [PyTorch 和 TensorFlow](docs/FRAMEWORKS.md#简体中文) · [用 LPIPS 比较图像](docs/PERCEPTUAL.md#简体中文) |
| 在一个 ONNX Runtime 会话中指定执行顺序 | [执行提供程序优先级、图优化和 CANN](docs/BACKENDS.md#执行提供程序优先级) |
| 核对多个逻辑设备的结果 | [指定各运行器的设备、检查 CANN 和 CUDA、离线复查](docs/DEVICES.md#简体中文) |
| 查看和编辑 ONNX 模型 | [追踪输出、提取子图和折叠常量](docs/GRAPH.md#简体中文) · [限制依赖输入数据的尺寸](docs/GRAPH.md#限制依赖输入数据的尺寸) · [复现并缩减故障](docs/DEBUG.md#简体中文) |
| 处理外部权重 | [拆分和重新打包 ONNX 模型，缺少权重时裁剪子图](docs/GRAPH.md#拆分和重新打包-onnx-模型) |
| 分别折叠常量分支 | [隔离常量求值失败](docs/GRAPH.md#隔离常量求值失败) · [对照 CLI 性能](benchmarks/README.md#分区常量折叠) |
| 推断张量形状 | [用 ONNX 保留符号维度](docs/GRAPH.md#用-onnx-静态推断形状) · [探测样本或子图切点](docs/GRAPH.md#用一组样本推断形状) · [复现 Iris 模型导出](examples/integrations/README.md#简体中文) |
| 在华为昇腾上运行 | [将 ONNX 转成 OM 并对比 NPU 与 CPU](docs/ASCEND.md#简体中文) · [离线核对 A3 和 950 型号](docs/ASCEND.md#核对-a3-和-950-的目标型号) · [运行五轮动态批量测试](examples/ascend/smoke.sh) · [离线复核 910B4、A3 和 950PR 结果](docs/ASCEND.md#在没有-npu-的机器上回放-mnist) |
| 构建和运行引擎 | [TensorRT 动态形状与策略回放](docs/TENSORRT.md#简体中文) · [ONNX 解析器](docs/TENSORRT.md#onnx-解析参数) · [构建参数](docs/TENSORRT.md#构建参数) · [TensorRT-RTX 离线构建与运行时缓存](docs/RTX.md#简体中文) · [GPU 原始字节示例](examples/trt) |
| 查看 TensorRT 网络 | [离线追踪引擎](docs/TRT_VIEWER.md#简体中文) · [查看解析后的网络](docs/NETWORK.md#简体中文) · [对照中间输出](docs/NETWORK.md#选择-tensorrt-中间输出) · [输入输出类型和布局](docs/TRT_IO.md#简体中文) · [通道转换](docs/TRT_IO.md#执行通道布局转换) |
| 管理内存和传输 | [流式加载引擎](docs/TENSORRT.md#流式加载引擎文件) · [激活值与权重预算](docs/TRT_MEMORY.md#简体中文) · [CUDA 数组与流](docs/CUDA.md#简体中文) |
| 定位精度损失 | [校准 INT8](docs/CALIBRATION.md#简体中文) · [重复构建并定位问题层](docs/ENGINE_DEBUG.md#简体中文) · [采集调试张量](docs/TRT_DIAGNOSTICS.md#简体中文) · [查看层统计](docs/TRT_TENSOR_INFO.md#简体中文) |
| 开发自定义算子 | [CPU 参考实现](docs/PLUGINREF.md#简体中文) · [匹配、替换和调优子图](docs/PLUGINS.md#简体中文) · [TensorRT Python 插件](docs/PYTHON_PLUGINS.md#简体中文) |
| 调整模型以便部署 | [将 TensorFlow 转为 ONNX 或引擎](docs/FRAMEWORKS.md#将-tensorflow-转为-onnx) · [生成改图和引擎构建脚本](docs/TEMPLATES.md#简体中文) · [切分注意力和 MLP，在 CPU 上模拟两个分片](docs/SHARD.md#简体中文) |

### 按张量设置容差

沿用 FP16 示例，给两个输出分别设置容差。此命令退出码为 `0`，`normalize` 仍使用全局阈值。

```sh
moon run cmd/moontensorcheck -- examples/layers/fp32.json examples/layers/fp16.json --atol 0.001 conv:0.006 --rtol 0 pool:0.0002 --json
```

可单独给默认值、单独指定输出，或将两者组合。按最后一个冒号拆分，因此 `--atol scores:0:0.01` 设置的是 `scores:0` 的容差。`--check-error-stat`、`--error-quantile`、`--index-tolerance` 和 `--threshold` 写法相同。例如 `--check-error-stat max scores:0:quantile --error-quantile scores:0:0.95` 对这个输出检查第 95 百分位数，其他输出检查最大值。

`--abs-tol`、`--rel-tol`、`--infinities-compare-equal` 分别等价于 `--atol`、`--rtol`、`--equal-inf`。**注意输入顺序。** MoonTensorCheck 的相对误差以第一份输入为基准，Polygraphy 的简单比较以第二份为基准。[对照测试](tests/test_tolerances.py)让两者使用同一份基准数据。

可重复使用 `--atol-for NAME N` 和 `--rtol-for NAME N` 指定不同基准张量，未指定的界限分别回退到全局值。名称精确匹配、区分大小写。未知名称、重复设置同一张量的同一界限、负数或非有限容差均返回 `2`。仅显式配置的检查项会在报告中附上实际生效的 `atol` 和 `rtol`。

### 选择误差统计量

默认 `--check-error-stat elemwise` 保留原报告。选择 `max`、`mean`、`median` 或 `quantile` 时，工具对每个输出的绝对误差和相对误差分别做统计，任一统计量小于等于对应容差即通过。每个输出默认使用全局模式和容差，也可按名称单独设置。

```sh
moon run cmd/moontensorcheck -- examples/statistics/reference.json examples/statistics/actual.json --atol 0.5 --rtol 0.02 --atol-for spike 1 --check-error-stat quantile --error-quantile 0.75 --json
```

该示例返回 `1`。`spike` 的绝对误差为 0、0、0、4，线性插值得到第 75 百分位数 1，恰好等于容差。虽然有一个元素超差，这个张量仍通过。`mixed` 的两个元素分别满足不同的容差，逐元素超差数为 0，但绝对和相对误差的第 75 百分位数分别为 1.625 和 0.38，均超过相应界限，因此 `first_failure` 是 `mixed`。

| 模式 | `spike` 的绝对误差统计量 | 首个失败输出 |
| --- | --- | --- |
| `elemwise` | 逐元素判定 | `spike` |
| `max` | 4 | `spike` |
| `mean` | 1 | `mixed` |
| `median` | 0 | `mixed` |
| `quantile` 取 0.75 | 1 | `mixed` |

统计模式下，用 `status` 和 `stats.decision` 查看判定结论和实际统计值。超差数、比例、样本和诊断最大值仍描述逐元素误差。均值采用 float32 累加，中位数与分位数精确选取所需排名，每个误差通道最多保留 65,536 个候选差值。选用前请查看[特殊值与空张量规则](docs/PORTING.md#aggregate-decisions)。

如果只有 `spike` 允许出现离群值，可以单独对它使用第 75 百分位数，`mixed` 保持逐元素判定。相同数据这次通过，退出码为 `0`，报告仍列出 `spike` 在索引 `[3]` 处的超差值。

```sh
moon run cmd/moontensorcheck -- examples/statistics/reference.json examples/statistics/actual.json --atol 0.5 --rtol 0.02 --atol-for spike 1 --check-error-stat-for spike quantile --error-quantile-for spike 0.75 --json
```

可重复使用 `--check-error-stat-for NAME MODE` 为不同输出指定模式。分位数模式默认使用 `--error-quantile Q`，取值范围为闭区间 [0, 1]，默认值为 0.99。用 `--error-quantile-for NAME Q` 单独指定分位点时，该输出必须采用分位数模式。未知名称、重复设置同一输出的同一选项、给其他模式指定分位点都会返回 `2`。

### 比较整个张量

用余弦相似度检查方向是否接近，用 L2 限制整体偏差。第一条命令通过，第二条命令只有 `conv` 层失败，其 L2 距离约为 0.00523。

```sh
moon run cmd/moontensorcheck -- examples/layers/fp32.json examples/layers/fp16.json --metric cosine --json
moon run cmd/moontensorcheck -- examples/layers/fp32.json examples/layers/fp16.json --metric l2 --threshold 0.006 --threshold-for conv 0.005
```

在内存中可调用 `@mtc.compare_metric(reference, actual, metric="snr", threshold=20)`。L2 默认上限是 1e-5，余弦相似度、PSNR 和 SNR 默认下限分别是 0.997、30 dB 和 20 dB。基准张量放在前面，匹配成功的输出在 `checks[].metric` 中给出分数、阈值和判定。[这些指标](docs/PORTING.md#scalar-metrics)使用独立阈值，请勿同时传入 `--atol` 等逐元素选项。

### 检查分类排名

第一批预测的前两名交换了位置。严格比较前三名时，`logits` 失败。允许名次偏移一位后通过。

```sh
moon run cmd/moontensorcheck -- examples/ranking/reference.json examples/ranking/actual.json --top-k 3
moon run cmd/moontensorcheck -- examples/ranking/reference.json examples/ranking/actual.json --top-k 3 --index-tolerance 1 --json
```

用 `moon run cmd/moontensorcheck -- --top-k 3 examples/ranking/reference.json` 将索引导出为张量文档，再用 `--indices` 比较两份索引文件。Top‑K 对并列分数保留原顺序，可用 `--axis` 指定轴，默认是 −1。排名比较与 Polygraphy 一样按最后一维分行，容差为 N 时跳过每行基准的最后 N 个位置。要检查前 K 个位置，请取前 K + N 名。详见[排名比较规则](docs/PORTING.md#ranking)。

### 比较多个运行器和多轮输入

[样例文件](examples/runs/three.json)包含三个运行器，每个运行器都跑了三轮。第一条命令逐轮比较相邻运行器，首次失败就停止。第 0 轮中，运行器 1 和 2 的 `scores` 已经超差。第二条命令只比较运行器 0 和 1，其中两轮通过、一轮失败，平均 L2 为 0.0833，满足 0.1 的上限。

```sh
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --metric l2 --threshold 0.1 --fail-fast --json
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --metric l2 --threshold 0.1 --check-average
```

基准和候选结果分别保存在不同文件时，用 [`run --load-outputs baseline.json candidate.json`](docs/WORKFLOWS.md#对齐独立结果文件) 按轮对齐两个运行器。也可以一边读文件、一边读分轮目录，整个过程无需加载模型。

`--runs` 可以逐个读取[分轮保存的目录](docs/WORKFLOWS.md#逐轮比较保存结果)，也可以[分批读取单个大型 JSON 结果文件](docs/INDEXED_RUNS.md#简体中文)。[保存报告](docs/WORKFLOWS.md#不读原始张量重新设阈值)后可直接调整阈值复查。重复 `--pair I J` 可选择多对运行器，编号从 0 开始。用 `--runs FILE --validate` 检查每轮的 NaN。在 MoonBit 中先调用 `@mtc.parse_runs` 或 `@mtc.from_runs`，再调用 `@mtc.compare_accuracy`、`@mtc.postprocess` 或 `@mtc.validate_runs`。详见[结果格式与汇总规则](docs/PORTING.md#run-results)。

用 [`--compare simple distance_metrics`](docs/MULTI_COMPARE.md#简体中文) 一次检查容差、L2 距离和余弦相似度。保存评分后，可用 [Python 脚本](docs/OUTPUT_SCRIPTS.md#复用阈值规则)或 `@mtc.reevaluate_with_thresholds` 调整阈值，无需加载模型。实时运行时可用 `@mtc.compare_many` 和 `@mtc.multi_accuracy_stream` 传入具名比较函数。

用 [`--validate --compare simple l2`](docs/MULTI_COMPARE.md#同时检查有限值和精度) 在比较指定运行器的同时，检查所有运行器是否出现 NaN 或无穷值。JSON 报告分别列出 `validation` 和 `accuracy` 的结果。

如果只关心某个输出的第一名，可以用 [`--postprocess scores:top-1`](docs/MULTI_COMPARE.md#运行器输出后处理)。所有指标都会收到 `scores` 的类别下标，其他输出仍用原值。

用 [`run --use-subprocess`](docs/BACKENDS.md#隔离模型进程) 在模型切换时释放后端资源。加上 `--subprocess-timeout 30` 可以为每个运行器设置 30 秒的限时。

### 读写 NumPy 文件

可以直接比较 `.npy` 和 `.npz`，名称一致时也可以混合格式。下例会在当前目录创建两个新文件。请使用未占用的文件名，转换命令会拒绝覆盖已有文件。

```sh
moon run cmd/moontensorcheck -- convert examples/ranking/reference.json scores.npz
moon run cmd/moontensorcheck -- examples/ranking/reference.json scores.npz
moon run cmd/moontensorcheck -- convert scores.npz logits.npy --name logits
moon run cmd/moontensorcheck -- --validate logits.npy --json
```

单个 NPY 的默认名称是 `array`。用 `convert --name` 为它命名，或从多张量输入中选择一个输出。NPZ 保留成员名称，默认使用 DEFLATE 压缩，指定 `--store` 可以不压缩。详见[支持的数据类型与限制](docs/PORTING.md#numpy-arrays)。

### 与 Polygraphy 交换结果

用 `--runs` 直接检查 Polygraphy 保存的 NumPy 版 `RunResults`。下面的示例先生成一份同格式文件，查看每轮数据和分布，比较相邻运行器，再导出运行器 1 的第 1 轮结果。整个流程无需加载模型。

```sh
moon run cmd/moontensorcheck -- data convert examples/runs/three.json --polygraphy -o saved.json
moon run cmd/moontensorcheck -- inspect data saved.json --all --histogram --num-items 3 --json
moon run cmd/moontensorcheck -- --runs saved.json --metric cosine --threshold 0.99 --json
moon run cmd/moontensorcheck -- data convert saved.json --runner 1 --iteration 1 -o sample.npz
```

用 `inspect data` 可以直接[查看输入批次和已保存的精度报告](docs/WORKFLOWS.md#查看输入和已保存的精度报告)，无需运行模型。加上 `--all` 可以定位哪些轮次超过了阈值。处理[大型输入列表](docs/INDEXED_RUNS.md#回放单个输入文件)时，原生命令行直接从原文件分批读取。

`data concat` 追加轮次，`data join` 并列运行器，`data merge` 合并每轮的具名张量。输入格式和重名处理参见[数据命令](docs/PORTING.md#data-commands)。

### 单文件校验

```sh
moon run cmd/moontensorcheck -- --validate examples/validation/outputs.json
moon run cmd/moontensorcheck -- --validate examples/validation/outputs.json --check-inf --json
```

两条命令都返回 `1`。默认只检查 NaN，首个失败项是 `loss`。开启 `--check-inf` 后要求所有元素均为有限值，首个失败项变为含正无穷的 `scores`。与 Polygraphy 0.53.6 一致，此时即使指定 `--no-check-nan`，NaN 也会失败。单独使用 `--no-check-nan` 时只做统计，输入格式有效即返回 `0`。

每个张量都会统计 `nan_count` 和 `inf_count`，并给出启用规则拒绝的元素数 `invalid` 及前十个失败坐标和值。单文件模式不接受比较参数。

### 输入约定

每个 UTF-8 JSON 文件包含一个非空的 `tensors` 数组。基准文件应按执行顺序排列，待测文件的顺序可以不同。

```json
{
  "tensors": [
    {"name": "scores", "dtype": "float32", "shape": [1, 3], "data": [0.1, 0.2, 0.7]},
    {"name": "loss", "dtype": "float64", "shape": [], "data": [0.03]}
  ]
}
```

- `name` 非空、唯一，区分大小写。重复 JSON 键和重复张量名都会被拒绝。
- `shape` 为非负整数数组。数据按行优先展平，数量须等于各维之积。标量 `[]` 对应一个值，任一维长度为 0 时，数据数组为空。默认要求形状逐维相同。确认语义一致后，可[对齐改名或换轴的输出](docs/MATCHING.md#简体中文)。
- `dtype` 接受 `float16`、`bfloat16`、`float32`、`float64`、`bool`（用 0 或 1）以及 8/16/32/64 位有符号或无符号整数（`int8` 至 `uint64`）。整数必须在类型范围及 ±(2⁵³ − 1) 内。导出时应保存实际计算值，校验时统一用 `Double` 计算，允许跨精度比较。
- `data` 使用有限 JSON 数字。特殊值写作字符串 `"NaN"`、`"Inf"`、`"-Inf"`，也接受 `"+Inf"`、`"Infinity"`、`"-Infinity"`。

### 判定规则与报告

`--atol` 和 `--rtol` 默认均为 `1e-5`，必须是有限非负数。与 Polygraphy 的逐元素模式一致，任一误差达标即通过，边界取等号。

```text
abs_diff = |actual - reference|
rel_diff = abs_diff / (reference == 0 ? 2.220446049250313e-16 : |reference|)
pass     = abs_diff <= atol OR rel_diff <= rtol
```

逐元素模式下，NaN 总是失败。无穷值默认失败，启用 `--equal-inf` 后同号无穷值按零误差处理。空张量在形状相同时通过，超差比例为 0。

JSON 报告的 `checks` 先按基准顺序列出结果，再追加多余的输出。失败时 `first_failure` 给出首个失败名称。只有形状兼容的项才含 `stats`，名称映射和形状调整记录在 `alignment` 中。

| 字段 | 含义 |
| --- | --- |
| `status` | `pass`、`mismatch`、`missing`、`unexpected` 或 `shape_mismatch` |
| `stats.decision` | 仅统计模式提供，记录统计方式、可选分位点、绝对误差、相对误差及判定结果 |
| `count` / `mismatches` / `mismatch_ratio` | 元素总数、超差数、超差比例 |
| `max_abs_diff` / `max_abs_index` / `max_rel_diff` | 全部元素的最大误差及首个最大绝对误差位置，忽略 NaN，无可用值时省略 |
| `nan_pairs` / `inf_pairs` | 任一侧含 NaN 或无穷值的元素对数，分别计数 |
| `samples` | 前 10 个超差元素的坐标、两侧数值与误差，统计仍覆盖所有元素 |

报告中的非有限浮点数编码为字符串。成对比较会将两份输入读入内存，建议大模型按层导出、分批校验。

### 从 MoonBit 调用

`moon add Miiikuuu/moon_tensor_check` 安装已发布的模块。可以运行 `moon view Miiikuuu/moon_tensor_check` 查看已发布版本，与本地开发版核对。使用 0.57.0 时请参阅[容差示例勘误](https://github.com/Miiikuuu/MoonTensorCheck/issues/18)。

可以通过本地工作区引入源码。假设现有项目 `consumer` 与克隆的 `MoonTensorCheck` 位于同一目录，在它们的父目录运行 `moon work init MoonTensorCheck consumer`。如果已有工作区，则用 `moon work use MoonTensorCheck` 添加模块。

使用上述本地工作区时，在 `consumer/moon.mod` 的 `import` 列表中加入 `"Miiikuuu/moon_tensor_check@0.59.0"`，在调用方的 `moon.pkg` 中导入库。

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
}
```

下例传入两份 JSON 文本。比较不通过时返回 `false`，输入无效时抛出 `InputError`。

```moonbit
pub fn check(baseline : String, candidate : String) -> Bool raise @mtc.InputError {
  let result = @mtc.compare(
    @mtc.parse(baseline),
    @mtc.parse(candidate),
    atol=0.001,
    rtol=0.0,
  )
  result.passed
}
```

已有内存数据时，可用只读数组构造张量并传给 `from_tensors`。它与 JSON 入口共用同一套校验规则。下例中 `scores` 在索引 `[1]` 处超差，绝对误差为 0.5。

```moonbit
pub fn compare_in_memory() -> @mtc.Report raise @mtc.InputError {
  let baseline : @mtc.Tensor = {
    name: "scores",
    shape: [2],
    dtype: "float32",
    data: [1.0, 2.0],
  }
  let candidate = { ..baseline, data: [1.0, 2.5] }
  @mtc.compare(@mtc.from_tensors([baseline]), @mtc.from_tensors([candidate]))
}
```

比较各层输出前，可以先校验所有值是否有限。原有 `compare` 签名保持不变。

```moonbit
pub fn check_layers(reference : @mtc.Tensors, actual : @mtc.Tensors) -> Bool raise @mtc.InputError {
  let validation = @mtc.validate(actual, check_inf=true)
  if !validation.passed { return false }
  @mtc.compare_named(
    reference, actual, atol=0.001, rtol=0.0,
    atol_by_name={"conv": 0.006},
    rtol_by_name={"pool": 0.0002},
  ).passed
}
```

用 `compare_stat` 在 MoonBit 中复现全局分位数判定。若只对 `spike` 使用分位数，将两个全局统计参数替换为 `check_error_stat_by_name={"spike": "quantile"}` 和 `error_quantile_by_name={"spike": 0.75}`。

```moonbit
pub fn compare_p75(reference : @mtc.Tensors, actual : @mtc.Tensors) -> @mtc.Report raise @mtc.InputError {
  @mtc.compare_stat(
    reference, actual,
    check_error_stat="quantile", error_quantile=0.75,
    atol=0.5, rtol=0.02, atol_by_name={"spike": 1.0},
  )
}
```

### 开发与验证

JavaScript 测试需要 Node.js，CLI 测试只使用 Python 标准库。

```sh
moon fmt --check
moon check --deny-warn
moon test
moon test --release
moon test --target wasm-gc
moon test --target js
moon build --release
python3 tests/test_cli.py
```

在 Linux 上运行 `python3 tests/verify_package.py --install-cli` 可[验证独立安装](docs/REVIEW.md#验证安装包)。脚本使用临时目录，无需登录 Mooncakes。

以下步骤在 Linux 上用 Python 3.14 复现测试数据并执行 [Polygraphy 对照测试](tests/test_polygraphy.py)。仅开发验证需要这些 Python 依赖。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r tests/requirements.txt
.venv/bin/python examples/generate.py
git diff --exit-code -- examples
.venv/bin/python -m unittest discover -s tests -v
```

对照测试将两侧样本都转为 float64，以待测值、基准值的顺序调用 Polygraphy `SimpleCompareFunc`。先核对整体结论和可用的最大误差，再逐元素调用它核对超差数量和坐标。严格名称匹配、退出码和输入校验由本项目独立测试。

### 与 Polygraphy 比较性能

[联合校验与比较](benchmarks/README.md#联合校验与比较)列出回放两份运行结果的耗时和内存，也单独测量了内存中的有限值检查。

安装测试依赖后，用同一组数据分别测量两个库。[基准指南](benchmarks/README.md#简体中文)说明了计时范围、实测结果和版本间比较方法。JSON 项的 Python 端包含适配 MoonTensorCheck 文件格式的转换步骤。

```sh
.venv/bin/python benchmarks/run.py --output target/benchmark.json
```

### 来源与许可

参见[第三方声明](NOTICE)和[移植范围](docs/PORTING.md)。

MoonTensorCheck 采用 [Apache-2.0](LICENSE)。[比较逻辑](comparator/compare.mbt) 参考并移植自 NVIDIA [Polygraphy 的张量比较模块](https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py)，保留上游版权与许可声明。随附的两个 [ONNX Runtime 头文件](vendor/onnxruntime)保留其 [MIT 许可证](vendor/onnxruntime/LICENSE)。另见[项目简介](项目简介.md)。

[Back to English](#english) · [返回中文开头](#简体中文)

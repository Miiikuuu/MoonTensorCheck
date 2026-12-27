# Changelog

## 0.59.0

- Accept seven additional [Polygraphy option spellings](docs/TENSORRT.md#polygraphy-aliases) for TensorRT inspection, network I/O, workspace limits, calibration and tactic files.
- Link each upstream leaf command to a [behavior test and its limits](docs/POLYGRAPHY_COVERAGE.md#english). Compare the guide with the pinned CLI and library sources in CI.

## 0.58.0

- Assign a logical device ID to each live ONNX Runtime, AscendCL, TensorRT or TensorRT-RTX runner with `run --devices`. Preserve the original mapping when running workers in isolation.
- [Capture and replay five batches](docs/DEVICES.md#english) with the same feeds on CPU and device hosts. Check registration, compare devices, verify saved outputs and detect an injected error. New CANN provider and multi-GPU runs require a suitable host.

## 0.57.0

- Package the MoonBit library and native CLI together for Mooncakes. Include the embedded adapters, offline graph viewer and third-party licenses.
- Add a [tested score regression](README.mbt.md) and [independent installation checks](docs/REVIEW.md#verify-the-package) for the library and CLI. CI verifies the compiler floor, archive contents and four expected outcomes of the three examples.

## 0.56.0

- Choose [TensorRT ONNX parser flags](docs/TENSORRT.md#onnx-parser-flags) during inspection, conversion and inference or when generating a Python network template.
- Support plugin-based `InstanceNormalization`. Reject conflicts with compatible engines and check the parser's flags before parsing the model.
- Compare generated settings against Polygraphy 0.53.6, exercise native dispatch on CPU and provide a separate device test for native and plugin inference.

## 0.55.0

- Set [TensorRT builder controls](docs/TENSORRT.md#builder-controls) in MoonBit, from the CLI or in generated Python configurations. Limit auxiliary streams, select tactics, control timing and compilation caches and set hardware and tiling levels.
- Support `--fp8`, `--direct-io` and `--exclude-lean-runtime` on compatible builds. Reject conflicting settings and check the SDK's response before saving an engine.
- Compare generated options with Polygraphy 0.53.6 on CPU, test native dispatch against TensorRT headers and include an opt-in device comparison.

## 0.54.0

- Reuse a comparison script's [per-output threshold rules](docs/OUTPUT_SCRIPTS.md#reuse-a-threshold-rule) in `check accuracy`. The worker receives distinct output names in one request. MoonBit rechecks the selected scores without invoking the raw comparison.
- Expose `ScoreThreshold`, `reevaluate_with_thresholds` and `Hooks::reevaluate`. Reject missing measurements and mixed threshold families, preserve the saved aggregation by default and check the results against both Polygraphy and the original document.

## 0.53.0

- Accept [named Polygraphy scores](docs/OUTPUT_SCRIPTS.md#save-and-recheck-scores) from comparison scripts. Save the original thresholds, check averages and re-evaluate measurements offline.
- Add `from_scores` and `parse_comparison` for MoonBit callers. Validate metric and threshold pairs, preserve elementwise decisions and copy the supplied error statistics.
- Compare the [MNIST example](examples/ascend/mnist_outputs.py) with Polygraphy on recorded A3 outputs. Check every saved confidence score in the [CLI benchmark](benchmarks/README.md#python-output-callbacks).

## 0.52.0

- Enable [static ONNX shape inference](docs/GRAPH.md#infer-shapes-with-onnx) for graph editing, ONNX conversion and subgraph reduction with `--no-onnxruntime-shape-inference`. The optional Python `onnx` package handles inference without running the model.
- Keep symbolic dimensions and tensor descriptions when changing input shapes. Test with an unavailable native runtime, external weights, FP16 conversion and a numerical reduction.
- Add `--keep-dynamic` to the [Iris integration](examples/integrations/python/specialize_iris.py) and check predictions for 1, 7 and 30 rows across three exports.
- [Compare CLI latency](benchmarks/README.md#static-and-sampled-shapes) for static inference, a full sample and a subgraph cut. Validate each export with ONNX checker and CPU predictions.

## 0.51.0

- Add [sample-based shape inference](docs/GRAPH.md#infer-shapes-from-one-sample) to `surgeon sanitize` and `surgeon extract`. Accept a generated, saved or scripted sample. Explicit cut metadata takes priority.
- Expose `fallback_inference` in the native ONNX Runtime package. Request selected layer outputs and read dimensions without copying the activation values into MoonBit.
- Treat repeated identical opset imports as lint warnings and reject conflicting versions. Check all tensor contracts and predictions of a [real scikit-learn pipeline](examples/integrations/python/specialize_iris.py) against Polygraphy and the original export.

## 0.50.0

- Add [basic and recursive partitioning](docs/GRAPH.md#isolate-constant-evaluation-failures) for ONNX constant folding. Keep successful branches when a local evaluation fails. Report skipped groups and support a MoonBit callback for each failure.
- Check provider registration before partitioned folding and in [`inspect runtime --providers ... --verify`](docs/BACKENDS.md#provider-priority). A missing runtime or provider dependency fails the command.
- Test a shared constant ancestor, grouped outputs and an invalid Gather. Compare folded weights and outputs with Polygraphy and time both CLIs with the [partition benchmark](benchmarks/fold_partitions.py).
- Exclude timeout polling delays from the [CLI timing helper](benchmarks/cli_timing.py) used for output scripts and folding.

## 0.49.0

- Export [one numbered file per ONNX weight](docs/GRAPH.md#save-one-file-per-weight) with `--no-save-all-tensors-to-one-file`. Plan the same layout in MoonBit, reuse byte views and roll back new files across shards on failure.
- Inspect, convert or edit graph structure with `--ignore-external-data` when weights are unavailable. Retain 64-bit external ranges without allocating payloads. Accept `--do-shape-inference` when the weights are available.
- Add an affine model walkthrough and verify file interchange with Polygraphy, ONNX checker and ONNX Runtime.

## 0.48.0

- Set [provider priority](docs/BACKENDS.md#provider-priority) within an ONNX Runtime session using `--providers` or `--execution-providers`. Preview resolved names with `inspect runtime` and select any of the four Polygraphy graph optimization levels.
- Add ordered MoonBit session options and native CANN registration for ONNX on Ascend. Compare CPU and Azure sessions with Polygraphy. Verify the [CANN wheel](tests/backends/cann_wheel.py) on CPU and fail on a missing AscendCL library. CANN device execution remains unverified.

## 0.47.0

- Run [trusted Python postprocessors and comparators](docs/OUTPUT_SCRIPTS.md#english) with `--postprocess-func-script` and `--compare-func-script`. Keep raw captures and timing, reuse one interpreter for output callbacks and export named boolean verdicts.
- Use [iteration-aware MoonBit callbacks](iteration_test.mbt) with runner names and timings. Combine them with existing criteria, validation and fail-fast streaming.
- Replay [MNIST predictions and confidences](examples/ascend/mnist_outputs.py) from Ascend 910B4, A3 9382 and 950PR. Compare the same callbacks with Polygraphy and exercise cached, streamed and isolated ONNX Runtime runs.

## 0.46.0

- Add [downstream library checks](examples/integrations/README.md#english) for a scikit-learn ONNX export, a reloaded XGBoost booster, SciPy to OpenCV Sobel filters, OpenCV DNN on MNIST and a native Luna Flow matrix consumer. Save replayable NPZ pairs and verify the expected regressions against NumPy and Polygraphy.
- Check [physical Ascend boards](docs/ASCEND.md#check-an-a3-or-950-target) with `inspect board --ascend`. Allow ATC conversion to take a target from `--npu-id` and optional `--chip-id`. Keep the logical runtime device separate.
- Read an OM file's embedded target with `inspect model MODEL.om --atc`. Reject mismatched SoCs before loading AscendCL. Expose both checks in [MoonBit](backend/ascend/pkg.generated.mbti).
- Add [MNIST compilation reports and optional mixed BF16](examples/ascend/verify_mnist.py), including target readback and SHA-256 digests. Verify 12 offline builds for A3, 950PR and 950DT. Replay [A3 9382](examples/ascend/mnist-a3-9382.json) and [950PR](examples/ascend/mnist-950pr.json) logits for all three modes. See the [two-chip check](docs/ASCEND.md#compare-two-a3-chips). The 9381 and 950DT targets have offline coverage only.

## 0.45.0

- Add [Huawei Ascend](docs/ASCEND.md#english) as an optional native backend. Compile ONNX to OM with ATC, inspect logical devices and model contracts, run static or discrete batches, and compare with ONNX Runtime or saved outputs.
- Expose a [packed session](backend/ascend/pkg.generated.mbti) and a lazy runner. Reuse device buffers, validate each actual output shape and preserve caller-owned contexts.
- Include a [five-iteration device check](examples/ascend/smoke.sh) and a [recorded 910B4 MNIST run](examples/ascend/mnist-910b4.json) with separate score and Top-1 checks. Replay it offline and verify the results with [Polygraphy and NumPy](examples/ascend/check_polygraphy.py).

## 0.44.0

- Add [`data export-onnx`](docs/TENSORPROTO.md#export-an-onnx-test-directory) for feeds and optional references, with runner selection and graph checks. Include a self-contained model only with `--copy-model`.
- Verify the [MNIST round trip](examples/integrations/onnxruntime-mnist/verify_roundtrip.py) in both native and Polygraphy JSON using the original ONNX Runtime test tool. Check tensor names, shapes, types and bytes.

## 0.43.0

- Add [`data import-onnx`](docs/TENSORPROTO.md#import-a-model-test-directory) for a single case or a numbered suite. Write aligned input and expected-output directories for MoonTensorCheck or Polygraphy. Check anonymous ports, shapes and dtypes against an optional model.
- Expose `Model::output_metadata()`. Verify dense numeric fixtures with ONNX, ONNX Runtime and the Polygraphy streaming reader. Add an [offline MNIST comparison](docs/TENSORPROTO.md#verify-the-mnist-run) against the original integration reports and a controlled error.

## 0.42.0

- Read and write [standalone ONNX TensorProto files](docs/TENSORPROTO.md#english) with `backend/onnx`. Keep full 64-bit integer payloads in the packed API.
- Accept a single `.pb` file in the CLI for comparison, conversion, inspection and model replay. Verify 13 numeric and Boolean types against ONNX and replay a live CPU model.

## 0.41.0

- Add [`--save-heatmaps` and `--save-error-metrics-plot`](docs/ERROR_PLOTS.md#english) to simple comparisons. Write standalone SVGs with deterministic numeric filenames, explicit nonfinite counts and reference coordinates.
- Expose lazy, replayable error views via `compare_stat(on_output=...)`. Use the optional portable `tools/plot` package to render them without a GUI or Python.
- Compare the plotted values with Polygraphy's renderer inputs. Check the live, isolated, indexed and streaming paths. Include a real [ONNX Runtime MNIST regression](docs/ERROR_PLOTS.md#inspect-the-mnist-regression).

## 0.40.0

- Accept Polygraphy's `[DEFAULT] [NAME:VALUE ...]` syntax for absolute and relative tolerances, error statistics, quantiles and index displacement. Keep the existing `-for NAME VALUE` options. Split on the final colon to preserve tensor port names.
- Accept `--abs-tol`, `--rel-tol`, `--infinities-compare-equal` and the L2, PSNR, SNR and LPIPS `-tolerance` aliases. Reject duplicate settings across spellings.
- Exercise standalone files, live sessions, streamed and cached replay, and saved scores. Document the operand order used in [Polygraphy comparisons](docs/PORTING.md#compatibility-and-deliberate-differences).

## 0.39.0

- Feed [trusted Python preprocessing functions](docs/INPUT_SCRIPTS.md#english) to `data generate`, `check lint`, `run` and `convert --int8` with `--data-loader-script FILE.py[:FUNC]`.
- Import the optional native `data/script` package to pull one batch at a time or validate and cache all remaining inputs. Reuse one snapshot across isolated runners or shared INT8 calibration and inference.
- Verify real NumPy batches, generator cleanup, replay, errors and script generation. Run the documented commands and compile the public example as a separate MoonBit project.

## 0.38.0

- Generate [NumPy or PyTorch CPU sequences](docs/WORKFLOWS.md#generate-and-reuse-inputs) directly in MoonBit. Add the optional `backend` argument to `data_loader`, with `Numpy` as the default.
- Accept `--iters`, `--val-range` and `--data-loader-backend-module`. Match Polygraphy 0.53.6's unit interval for Torch floating samples. Verify draw order across precision changes and integer ranges.
- Add a [local ONNX Runtime integration](examples/integrations/onnxruntime-mnist/README.md#english) using the v0.23.0 CLI. Verify all ten scores per image and detect one controlled change even when the predicted digit stays the same.

## 0.37.0

- Add [run --use-subprocess](docs/BACKENDS.md#isolate-model-processes) and an optional per-runner timeout. Reuse inputs across isolated workers and compare their raw results in the parent.
- Check staged outputs against Polygraphy, preserve warm-up counts, and test failed loads and cleanup with real CPU sessions.

## 0.36.0

- Use a single ordered comparison for finite values and classify only exceptions. Preserve sample coordinates and counts for every NaN and infinity policy.
- Add [validation and joint replay benchmarks](benchmarks/README.md#validation-with-four-criteria) with raw measurements. Check verdict and score parity in CI without platform-specific timing limits.

## 0.35.0

- Add [`run --gen-script FILE`](docs/TEMPLATES.md#replay-a-run-command) and `--gen -` to generate Python that replays a native run. Keep each argument literal and forward the CLI exit code.
- Separate runner planning from loading graphs and building engines. Test import without execution, direct and scripted CPU reports, and pass and fail decisions against scripts generated by Polygraphy.

## 0.34.0

- Write each input as a [raw binary tensor](docs/BACKENDS.md#capture-input-bytes) with `run --save-input-blob [DIR]`. Reuse the tensor serializer and skip warm-up calls. Reject unsafe names and existing iteration directories.
- Accept several paths after `--load-inputs` or `--load-input-data`. Support `--sequential-runners` and extensionless input and output directories for cached inference. Keep the existing directory semantics of `--stream`.
- Check for conflicting save paths before model execution. Verify little-endian bytes against NumPy and both Polygraphy runner modes.

## 0.33.0

- Combine [finite-value validation and accuracy](docs/MULTI_COMPARE.md#check-finite-values-and-accuracy-together) with `--validate --compare NAME...`. Check every runner, including those outside selected pairs. Retain separate diagnostics and the original validation-only defaults.
- Add `evaluate_runs` and `evaluation_stream` for in-memory and batched data. Postprocessing runs once per runner per visited sample.
- Propagate the Polygraphy CLI return code in reference tests and cover both successful and failing decisions.

## 0.32.0

- [Compare saved runners side by side](docs/WORKFLOWS.md#compare-separate-result-files) with `run --load-outputs A B` or `--load-results`. Replay aligned iterations from files or directories without a model. Keep `--runs A B` for appending iterations.
- Share alignment with streamed live inference. Reject unequal iteration counts and changes to each source's own runner order. Accept the input and output file aliases used by Polygraphy.
- Test the upstream CLI and recorded scores directly. Extend the [multi-criterion benchmark](benchmarks/README.md#multiple-criteria) to independent runner files.

## 0.31.0

- Apply [Top-K rules by output](docs/MULTI_COMPARE.md#postprocess-runner-outputs) before live or saved validation and comparison. Support `--postprocess` and `--postprocess-func` with a default K, named overrides and separate axes. Keep the model outputs saved by `--save-outputs` unchanged.
- Add `RunStream::with_postprocess` to apply a custom transform once per visited runner and sample across all criteria and pairs. Check early exit, global iteration numbers and parity with Polygraphy and ONNX Runtime.

## 0.30.0

- [Apply multiple comparison criteria](docs/MULTI_COMPARE.md#english) to the same runner outputs in cached, streamed and saved runs. Expand ordered distance and quality groups and support separate per-output thresholds. Complete the current pair before stopping on a failure.
- Add `compare_many`, `multi_accuracy_stream` and named callbacks. Export all criteria in one Polygraphy `AccuracyResults` file and inspect or recheck native and upstream reports.
- Verify the number of model calls with a PyTorch forward hook. Check ONNX Runtime replay, model-free LPIPS rechecks and [four-metric performance](benchmarks/README.md#multiple-criteria).

## 0.29.0

- [Read large input lists in batches](docs/INDEXED_RUNS.md#replay-a-single-file-of-inputs) for inspection, metadata checks, splitting, sample extraction, calibration input loading and model replay. Support native `inputs` arrays, Polygraphy feed dictionaries and models without inputs.
- Add native `open_data_index` and `DataReader` APIs alongside the run-only reader. Reuse direct NumPy payload decoding for individual feed files. Extend the [benchmark](benchmarks/README.md#input-lists) and [runnable example](examples/runs/read/main.mbt) to inputs.

## 0.28.0

- [Inspect saved feeds and accuracy results](docs/WORKFLOWS.md#inspect-inputs-and-saved-scores) without runners or raw model outputs. Count every iteration, keep original thresholds and display all saved criteria, including elementwise and boolean verdicts.
- Add portable `data_inspector` and `inspect_accuracy` APIs. Support the `-a`, `-s`, `-n` aliases and `--line-width` for text previews. Reject mixed input and result directories before printing a partial report.

## 0.27.0

- Read large native and Polygraphy run files in [aligned batches](docs/INDEXED_RUNS.md#english). Reuse this reader for comparisons, validation, inspection, splitting, selected iterations, TensorRT measurements and model replay.
- Add the native `json/reader` package for random access and the portable `inspection_stream` API for summaries. Allow `inspect data` to read run directories. Validate the active file after an early verdict and remove incomplete splits on errors.
- Extend the [streaming benchmark](benchmarks/README.md#iteration-directories) to compare wall time, peak RSS and reports from two CLI builds and Polygraphy.
- Keep the graph overview at the same scale after zooming in or out on narrow screens.

## 0.26.0

- Export a [standalone graph viewer](docs/TRT_VIEWER.md#english) for parsed TensorRT networks and detailed optimized engines, including saved JSON. Follow tensors between layers, inspect profile bounds and compare declared layouts with recorded values.
- Share the offline renderer with ONNX. Add keyboard navigation, filters for missing and nonfinite measurements, and checks for ambiguous connections. Verify the controls in headless Chromium when available.

## 0.25.0

- Match recorded [tensor measurements](docs/TRT_TENSOR_INFO.md#english) to detailed TensorRT layer inputs and outputs with `inspect model --combine-tensor-info`. Report unmatched names and keep actual sample shapes alongside engine dimensions.
- Replay a saved layer dump on a CPU. Accept Polygraphy and native results, named outputs and NumPy files. Compare live annotations with Polygraphy on the same engine.

## 0.24.0

- Mark named or unfused [TensorRT debug tensors](docs/TRT_DIAGNOSTICS.md#english), include them in native and Python-plugin results and cap each inference's raw capture at 8 MiB by default. Allow zero to disable capture.
- Support decomposable TensorRT attention boundaries and report which layers accepted the fallback.
- Preserve ordinary engine outputs when comparing marked tensors with an independent ONNX Runtime reference. Add paired GPU tests and a [packed example](examples/trt/diagnostics).

## 0.23.0

- Execute TensorRT channel layouts with ordinary logical inputs and outputs. Check device strides and vector widths for each binding, restore channel order and validate sizes including padding.
- Share up to 512 KiB of pinned staging per formatted session. Expose `channel_staging_bytes` in memory statistics for both native sessions and Python plugin workers.
- Add a [packed example](examples/trt/layout), [hardware checks](tests/accelerators/test_layouts.py) and [CPU byte comparisons](benchmarks/trt_layout.py) against Polygraphy.

## 0.22.0

- [Constrain TensorRT I/O types and layouts](docs/TRT_IO.md#english) by tensor name or across every port, after intermediate output selection. Support network inspection, snapshots, engine builds and trusted Python plugins.
- Record accepted constraints and report the actual engine layout and vectorized dimension. Validate incompatible names and settings before saving artifacts.

## 0.21.0

- Control [TensorRT execution memory](docs/TRT_MEMORY.md#english) with static, per-profile and runtime activation allocation. Inspect memory bounds without creating a context and query required and reserved bytes in live packed sessions, including plugin workers.
- Enable activation resizing through `--preview-features runtime_activation_resize_10_10` and opt in to weight streaming on strongly typed builds. Choose the resident GPU budget in bytes or percent, request automatic sizing or disable streaming. Keep existing default allocations. Provide a [two-projection example](examples/trt/memory) and [SDK checks](tests/accelerators/test_memory.py).

## 0.20.0

- [Select TensorRT intermediate outputs](docs/NETWORK.md#select-intermediate-tensorrt-outputs) by ordered names, globs or layer types. Apply exclusions and check the final output list during parsing and engine construction, including builds using trusted Python plugins.
- Compare intermediate tensors across ONNX Runtime, TensorRT and Polygraphy plans. Keep ONNX and TensorRT output selectors independent in mixed runs. Reject incompatible selection requests before writing an engine or timing cache.

## 0.19.0

- [Align renamed and transposed outputs](docs/MATCHING.md#english) explicitly or use Polygraphy's name heuristics. Preserve strict defaults, original metadata and reference coordinates for failures.
- Read permutations directly for error statistics and scalar metrics. Use the same match policy across live, streamed and recorded runs, rankings, and LPIPS.
- Bound median and quantile workspace with exact rank selection. Check bucket boundaries, ties, nonfinite values and layout changes against sorted results, NumPy and Polygraphy.

## 0.18.0

- Export a [TensorRT network view](docs/NETWORK.md#english) before optimization using `convert --convert-to onnx-like-trt-network`. Inspect a saved JSON network offline and render a local HTML graph with the MoonBit CLI. The visualization omits weights and cannot run inference.
- Preserve typed layer attributes, dynamic dimensions, multiple outputs and low-bit port types. Keep numeric representations intact across the optional Python worker so offline replay reproduces the direct export.
- Compare views with Polygraphy and verify the bilingual walkthrough, external weights and Python plugin replay. Rebuild the optional TensorRT module for the new inspection fields.

## 0.17.0

- Load trusted TensorRT plan files with a seekable reader. Host reads go directly to the SDK, and device reads share at most 1 MiB of pinned memory per active reader.
- Include read counts, seek counts and staging bytes in engine inspection. In-memory plans keep their direct load path.
- Add CPU checks for file offsets and truncation, optional CUDA callback tests and a fresh-process memory benchmark. Rebuild the optional TensorRT module to enable streaming.

## 0.16.0

- [Inspect CUDA and exchange packed arrays](docs/CUDA.md#english) using an optional runtime library, typed views, reusable capacity and ordered transfers. No GPU dependency is added to the comparison library.
- Retain live device buffers until their transfers finish. Bound page-locked staging per stream and allow `pinned_limit=0`. [Measure byte-exact round trips](benchmarks/README.md#cuda-copies) against Polygraphy and the initial implementation.

## 0.15.0

- [Convert trusted TensorFlow models to ONNX](docs/FRAMEWORKS.md#convert-tensorflow-to-onnx) with `convert --tf` or `@tf.to_onnx`. Carry port aliases into the exported graph, select the opset and control converter optimizations.
- Validate the ONNX structure, reuse native graph edits and compare exported models with [Polygraphy and TensorFlow](tests/frameworks/test_tf.py) on saved inputs. [Benchmark complete exports](benchmarks/README.md#tensorflow-conversion).
- [Build a TensorRT or RTX plan](docs/FRAMEWORKS.md#build-a-tensorrt-or-tensorrt-rtx-engine) directly from a TensorFlow graph. RTX now supports in-memory ONNX for inspection, compilation, packed inference and lazy runners.

## 0.14.0

- [Find unbounded shape controls](docs/GRAPH.md#limit-data-dependent-sizes) on Range, Pad, Resize, Tile and Expand using `inspect model --list-unbounded-dds`.
- Apply default and per-tensor limits with `--set-unbounded-dds-upper-bound` in `surgeon sanitize`, `convert` or `run`, or call `Model::set_upper_bound`. Preserve tensor names and integer precision, reject incompatible types and opsets, and check [the exported graph](tests/backends/test_bounds.py) against Polygraphy and ONNX Runtime.
- [Reuse the dependency order](benchmarks/README.md#upper-bounds-on-data-dependent-shapes) to avoid rebuilding intermediate graphs. Reserve local names inside control-flow branches during insertion, subgraph extraction, precision conversion and clipping.

## 0.13.0

- [Register TensorRT Python plugins](docs/PYTHON_PLUGINS.md) with `--python-plugins` and explicit `--allow-python`. Run registration and the existing C++ SDK module in a dedicated worker with an optional pybind11 extension that preserves plugin fields during serialization. Keep native sessions independent of Python.
- Exchange in-memory models, plans and calibration batches as bounded binary frames. Share shape checks, timing and calibration caches, tactic replay, packed sessions and inference reports.
- Add a [CUDA operator and replacement rule](examples/plugins/qdp), a packed MoonBit example and [bidirectional Polygraphy checks](tests/accelerators/test_python_plugins.py). [Transfer large packed device tensors](benchmarks/README.md#tensorrt-python-plugins) without allocating a second pinned host buffer per port.

## 0.12.0

- [Build TensorRT-RTX engines](docs/RTX.md) with explicit compute capabilities or with the current GPU. Support offline CPU compilation, ONNX metadata and layer inspection, shared profile syntax and separate runtime caches.
- Run a trusted plan or an ONNX file through an isolated SDK process. Share the MoonBit runner lifecycle, packed buffers, run reports and cached or streaming input replay.
- Add [offline tests and optional GPU cross-loading checks](tests/rtx) against Polygraphy 0.53.6, a [packed example](examples/rtx) and [runner measurements](benchmarks/README.md#tensorrt-rtx). Bound CUDA host registration to 4 MiB in each direction and write eligible outputs directly to shared memory.

## 0.11.0

- [Compare image outputs with LPIPS](docs/PERCEPTUAL.md) on the CPU using a local AlexNet 0.1 graph. Prepare and verify weights once, then score without Python or network access.
- Expose a portable scorer callback, a lazy native session, per-output bounds, iteration averages and model-free threshold changes. Reject missing scores instead of passing a skipped check.
- Test real [Polygraphy interoperability](tests/perceptual), including batch and channel layouts, shifted frames, cached and streamed inference and both directions of report exchange.

## 0.10.0

- Add optional [PyTorch and TensorFlow runners](docs/FRAMEWORKS.md) with input contracts, port bindings, recorded outputs and streaming. Compare three runtimes in one native CLI command.
- Export frozen TensorFlow graphs and TensorBoard data, capture per-call timelines and test SavedModel, Keras and checkpoint loading. Support PyTorch factories, exported programs and legacy TorchScript.
- Keep a worker alive per active session with deadlines, binary tensor transfers, packed buffers and optional anonymous shared memory on Linux. Include CPU integration checks, a CUDA differential test and [runner measurements](benchmarks/README.md#framework-runners).

## 0.9.0

- [Register CPU plugin references](docs/PLUGINREF.md) and compare three built-in operators against ONNX Runtime and Polygraphy. Include portable and vectorized normalization kernels.
- [Match and replace ONNX subgraphs](docs/PLUGINS.md) with declarative rules or explicitly trusted Python hooks. Exchange Polygraphy configs and preserve values used in nested graphs.
- Tune individual matches on TensorRT or ONNX Runtime, validate before and after timing and save the winning configuration in a machine-readable report. Keep the original graph on ties or failed trials.

## 0.8.0

- Generate editable [ONNX GraphSurgeon and TensorRT scripts](docs/TEMPLATES.md). Exchange network and builder loaders with Polygraphy, including shape profiles and existing calibration caches.
- [Shard attention and gated MLPs](docs/SHARD.md) using Polygraphy-compatible JSON hints. Write a single context-parallel graph or separate tensor-parallel rank models. Compare simulated ranks against the original models on CPU.
- Add batch ONNX rewrites with typed attributes and preserve packed low-precision bits when partitioning initializers. Keep public tensor names and roll back newly created rank files on failure.

## 0.7.0

- [Repeat TensorRT builds and search layer precisions](docs/ENGINE_DEBUG.md). Archive tactics and engines by verdict. Verify the final recommendation with a fresh build, including after replay.
- [Calibrate INT8](docs/CALIBRATION.md) with four algorithms. Use representative batches, optimum profile shapes, shape tensor values and Polygraphy-compatible caches. Rebuild the optional TensorRT module for ABI 4.
- Include visible NPY and NPZ files alongside JSON in ordered input and output replay directories. Direct `--runs` directories still read saved JSON runs.

## 0.6.0

- Add an [optional TensorRT backend](docs/TENSORRT.md) for Linux. Build ONNX models, inspect parser support, profiles and fused layers, compare serialized engines and ONNX Runtime using cached or streamed inputs.
- Save and load timing caches or Polygraphy tactic records. Inspect tactic files and compare passing and failing choices offline. Preserve full 64-bit identifiers.
- Add typed packed GPU sessions, data-dependent output sizes, direct FP32 conversion and overlapped transfers. Include [hardware tests](tests/accelerators) and [paired benchmarks](benchmarks/README.md#direct-tensorrt-inference).

## 0.5.0

- [Repeat checks and reduce ONNX failures](docs/DEBUG.md). Match exit codes and diagnostic patterns, save iteration checkpoints, collect artifacts and resume from Polygraphy debug replays.
- Extract graph windows across inputs and outputs. Search with bisection or linear scans, verify the failing case and optionally retain a passing model. Include an executable [numeric regression check](examples/debug/check_bias.py).

## 0.4.0

- Convert ONNX models with external weights, repack tensor slices and lower supported FP32 operators to FP16 while retaining public I/O types.
- Inspect 2:4 sparsity, prune eligible weights, exchange weightless models with Polygraphy and generate seeded proxy weights. Add [graph benchmarks](benchmarks/graph.py).
- Read ONNX graphs and dense initializer data in MoonBit. Inspect nodes and attributes without loading a runtime. Save an offline interactive HTML viewer.
- Check graph structure, report invalid and skipped nodes, and optionally execute generated or saved feeds. Inspect the runtime version and providers. See [graph commands](docs/GRAPH.md).
- Extract and rejoin subgraphs, insert operators, mark intermediate outputs, change shapes and fold deterministic constant regions. Preserve lexical dependencies and pass through opaque fields.
- Support zero-input models and empty per-iteration feeds. Keep output sets nonempty. Write edited graphs directly into the serialized model buffer.

## 0.3.0

- Add lazy runner activation, cleanup, timing, warm-up and streamed runner groups. Support native ONNX Runtime with CPU, CUDA or TensorRT execution providers.
- Inspect model inputs and outputs, generate or replay feeds, save results, compare multiple models or providers and reuse saved accuracy reports. See the [model walkthrough](docs/BACKENDS.md).
- Expose packed tensor storage and a packed session for direct buffer exchange. Add an [ONNX Runtime benchmark](benchmarks/runner.py), CPU parity checks and opt-in hardware tests.

## 0.2.0

- Add numeric NPY and NPZ import, export and conversion. Support checked integer and boolean dtypes, endian conversion, Fortran arrays and compressed archives.
- Read and write NumPy-backed Polygraphy run and input JSON. Add sample selection, concatenation, joining, merging and finite-value inspection.
- Stream comparisons and validation across ordered files and iteration directories. Add `data split` and stop reading after a fail-fast verdict.
- Export Polygraphy accuracy files and recheck saved scalar scores with new thresholds, per-output settings and aggregation modes.
- Validate fixed, bounded and symbolic input metadata. Generate reproducible NumPy-compatible inputs and cache them for multiple runners. Support explicit name mappings, axis permutation, reshaping and checked casts.
- Follow the [input and report examples](docs/WORKFLOWS.md). The core library and these workflows run without Python or a model backend.

## 0.1.0

- Compare in-memory and JSON tensors by exact name and shape. Diagnose the first failure, report bounded samples and validate NaN and infinity independently.
- Configure per-output absolute and relative tolerances, error statistics, quantiles and scalar metric thresholds. Compare L2 distance, cosine similarity, PSNR and SNR.
- Export stable Top-K indices or compare precomputed rankings. Compare multiple runners and iterations, including per-sample summaries and average verdicts.
- Reproduce the three [proposal](项目简介.md) scenarios. Verify the public MoonBit library, native CLI and [Polygraphy parity tests](tests). See the [benchmark methodology](benchmarks/README.md).
- The initial file interface uses JSON. Run models separately and export their outputs. See the [migration plan](docs/MIGRATION.md) for later stages.

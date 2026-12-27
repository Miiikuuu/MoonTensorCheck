# Polygraphy porting guide

The [command and library inventory](POLYGRAPHY_COVERAGE.md#english) maps the supported workflows, their behavior tests and the remaining gaps in the pinned upstream release.

MoonTensorCheck runs models and compares saved outputs and in-memory tensors. Its numerical reference is [NVIDIA Polygraphy 0.53.6][version] from TensorRT commit [`98adec8234`][revision]. The [test dependencies](../tests/requirements.txt) pin the same release. The port covers floating-point elementwise and aggregate comparisons, four built-in scalar metrics, optional LPIPS, Top-K, ranked indices, multi-runner comparisons and validation. Model execution, GPU backends, calibration and the other Polygraphy metrics are outside v0.1.

## Package boundaries

```text
cmd/moontensorcheck → root library → comparator → datatype
                            │               ↑          ↑
                            ├→ json → data → common ───┘
                            └→ numpy → comparator
```

- The CLI also calls [backend/onnxrt](../backend/onnxrt) → [backend/base](../backend/base) → root. The root has no dependency on a runtime. Native handles follow [MoonBit FFI ownership](https://docs.moonbitlang.com/en/latest/language/ffi.html). The C adapter pins borrowed inputs until the runtime finishes, copies output values into owned arrays and releases resources on both normal and error paths.
- The [root package](../lib.mbt) exposes `parse`, `from_tensors`, `compare`, `compare_named`, `compare_stat`, `compare_metric`, `compare_lpips`, `validate` and the report types through one import. It keeps the original `@mtc.InvalidInput` constructor available to callers.
- The [JSON reader](../json/serde.mbt) decodes documents and special float strings. Both the reader and in-memory callers use [the same validator](../comparator/tensor.mbt) to build an ordered set of tensors.
- The [comparator](../comparator) operates on immutable shapes and samples. It has no dependency on the JSON reader, filesystem or CLI. The report types derive `ToJson` for consumers.
- [Common metadata](../common) checks input shapes and types. [Data utilities](../data) generate and adapt inputs, assemble runs and compute summaries. The [NumPy package](../numpy) implements file interchange using the shared [datatype definitions](../datatype).
- The [shared offline renderer](../internal/graphview) embeds a graph as escaped JSON. The ONNX and TensorRT adapters prepare display data. Opening the HTML needs no runtime or web server.
- The [native CLI](../cmd/moontensorcheck) handles arguments, file access, output formatting and exit codes. A future input adapter can call `from_tensors` without changing the numerical code.

## Source map

The links in the first column point to the pinned revision. A matching responsibility in the table does not imply identical APIs or file formats.

| Polygraphy | MoonTensorCheck | Scope |
| --- | --- | --- |
| [Plugin matching][plugin-base], [replacement][plugin-replace], [tuning][plugin-tune] and [search][plugin-search] | [Rules and search](../tools/plugin), [CLI](../cmd/moontensorcheck/plugin.mbt) and [guide](PLUGINS.md) | Closed subgraphs, YAML exchange, optional hooks, per-occurrence greedy and exhaustive search, validated CPU and TensorRT trials |
| [PyTorch][pyt-runner], [TF runner][tf-runner], [loaders][tf-loader] and [graph helpers][tf-util] | [PyTorch](../backend/pyt), [TensorFlow](../backend/tf) and [worker](../internal/worker) | Explicit trusted sources, persistent CPU or CUDA runners, TF2 compatibility sessions, graph freezing, port aliases, packed I/O and traces |
| [PerceptualMetricsCompareFunc][lpips] | [MoonBit scorer](../metrics/lpips), [model preparation](../examples/perceptual/prepare.py) | AlexNet 0.1, strict shapes, batch mean and maximum score. Unavailable scores are errors. |
| [TensorRT-RTX configuration][rtx-config] | [Target checks](../backend/tensorrt_rtx/config.mbt), [compiler](../backend/tensorrt_rtx/config.py), [execution](../backend/tensorrt_rtx/runner.py) | Explicit GPU or target SMs, engine and JIT cache handling |
| [TensorRT Python plugin imports][plugin-tune] | [Worker](../backend/trt/python_plugins.py), [callback host](../backend/trt/native/python.cpp), [MoonBit options](../backend/trt/config.mbt) | Explicit execution permission, module ordering, per-worker registration and validation on real engines |
| [OnnxFromTfGraph][onnx-loader] and [TF graph loading][tf-loader] | [MoonBit export](../backend/tf/export.mbt) and [conversion worker](../backend/tf/export.py) | Optional tf2onnx conversion of trusted graphs, named ports, opset selection and optimization. |
| [DDS discovery][onnx-dds], [model inspection][inspect-model] and [SetUpperBound][onnx-loader] | [ONNX size controls](../backend/onnx/upper_bound.mbt) | Top-level shape symbols, typed Min, broadcast bounds, explicit tensor names and defaults. Named controls must have a producer. |
| [CUDA streams and device arrays][cuda] | [Loader and ownership](../cuda/runtime.c), [arrays](../cuda/array.mbt), [transfers](../cuda/stream.mbt) | [Native CUDA](CUDA.md#english) with packed tensors, aligned views, explicit completion and bounded pinned staging |
| [TensorRT FileReader][trt-reader] and [EngineFromPath][trt-loader] | [Native reader](../backend/trt/native/file_reader.cpp), [file cursor](../backend/trt/native/plan_file.hpp) | Seekable regular files, direct host reads and bounded copies to device memory. TensorRT selects the destination. |
| [OnnxLikeFromNetwork][trt-view] and [layer attributes][trt-params] | [Network reader](../backend/trt/native/network.cpp), [typed snapshot](../backend/trt/snapshot.mbt) and [graph writer](../backend/onnx/snapshot.mbt) | [Visualization only](NETWORK.md#english). Pre-optimization graph, selected parameters, offline JSON replay and no weight buffers |
| [Default output matching][output-match] and [shape adaptation][output-shape] | [Matching policy](../comparator/matching.mbt) and [strided reads](../comparator/transpose.mbt) | Optional case-insensitive substring or position fallback, deterministic one-to-one assignment and reference-oriented layout conversion |
| [ModifyNetworkOutputs][trt-select] and [layerwise marking][trt-mark] | [MoonBit selection](../backend/trt/outputs.mbt), [name resolution](../backend/trt/native/outputs.hpp) and [network edits](../backend/trt/native/outputs.cpp) | [Live parser and builder](NETWORK.md#select-intermediate-tensorrt-outputs), including exclusions. Detect internal control-flow outputs and reject an empty final set |
| [TrtRunner context allocation][trt-allocation], [V2 weights][trt-budget], [preview flags][trt-preview] and [runner flags][trt-memory-options] | [Typed controls](../backend/trt/memory.mbt), [context storage](../backend/trt/native/memory.cpp) and [CLI](../cmd/moontensorcheck/trt_memory.mbt) | [Strongly typed builds](TRT_MEMORY.md#english), resident bytes and retained activation capacity. SDK 10.16 V2 path, no legacy V1 budget calls |
| [SetTensorDatatypes and SetTensorFormats][trt-io] | [Validated mapping](../backend/trt/io.mbt), [port constraints](../backend/trt/native/io.cpp) and [command arguments](../cmd/moontensorcheck/trt_io.mbt) | [TensorRT I/O guide](TRT_IO.md#english). Apply output selection first. Reject conflicting all-port and per-port definitions of a property |
| [Vectorized I/O][trt-vector] and [TrtRunner][trt-vector-run] | [Layout conversion](../backend/trt/native/layout.hpp), [CUDA staging](../backend/trt/native/layout.cpp) and [example](../examples/trt/layout) | Preserve logical tensor order. Read the engine format and check actual strides before executing dense channel layouts. [Hardware scope](TRT_IO.md#run-channel-layouts) |
| [MarkDebug][trt-mark-debug], [SetDecomposableAttentions][trt-decompose] and [TrtRunner debug callbacks][trt-debug-listener] | [Network options](../backend/trt/diagnostics.mbt), [layer edits](../backend/trt/native/diagnostics.cpp) and [callback](../backend/trt/native/debug_capture.cpp) | Append intermediate outputs by name. Keep regular bindings on name collisions. [Raw byte budget](TRT_DIAGNOSTICS.md#limit-memory) and per-inference lifetime |
| [TensorInfo][trt-stats], [inspector port matching][trt-stats-match] and [CLI option][trt-stats-option] | [Layer statistics](../backend/trt/tensor_info.mbt) and [offline replay](TRT_TENSOR_INFO.md#english) | First sample, exact names and JSON measurements with coverage counts. CPU replay of a detailed inspector dump. |
| [TensorRT graph extraction][trt-graph] and [graph data][viewer-data] | [Engine and network views](../backend/trt/viewer.mbt) and [shared renderer](../internal/graphview) | Standalone HTML with engine profiles, port layouts and measurements. Keep the complete inspector layer list on TensorRT 10, including engines with multiple profiles. |
| [RunResults splits and loading][run-split], [per-iteration writer][iter-writer] | [JSON index](../json/reader), [CLI replay](../cmd/moontensorcheck/replay.mbt) and [data inspection](../data/inspect.mbt) | Process files or directories in order. The MoonBit reader adds range reads for aligned batches in a saved run or input list. |
| [Inspect data][inspect-data] and [StreamingDataLoader][streaming-loader] | [Input batches](../data/inspect.mbt), [saved scores](../comparator/inspect.mbt) and [CLI](../cmd/moontensorcheck/inspect_data.mbt) | Inspect input and output directories and complete saved comparisons. Keep per-sample counts distinct from averaged verdicts. |
| [Multiple functions][multi-compare], [groups][multi-groups] and [thresholds][multi-bounds] | [Named functions](../comparator/multiple.mbt), [stream](../comparator/stream.mbt) and [arguments](../cmd/moontensorcheck/criteria.mbt) | One output pair shared by all criteria. Preserve first selection order and aggregate each report separately. |
| [Postprocessing arguments][postprocess-args] and [TopKPostprocessFunc][topk] | [Top-K parsing](../cmd/moontensorcheck/postprocess.mbt) and [stream transformations](../comparator/stream.mbt) | Apply a default or named rules before validation and comparison. Keep raw outputs and original runtimes. |
| [Script arguments][output-args], [postprocessing][postprocess-args] and [InvokeFromScript][invoke-script] | [Native callbacks](../comparator/script), [worker protocol](../internal/worker/scripts.mbt) and [option handling](../cmd/moontensorcheck/output_scripts.mbt) | Supply named arrays, runner identity and timing, then check named boolean decisions. |
| [Loaded result groups][saved-groups] and [runner alignment][saved-aligned] | [Output readers](../cmd/moontensorcheck/replay.mbt), [comparison](../cmd/moontensorcheck/infer.mbt) and [join](../data/dataset.mbt) | Compare live and saved runners or only saved files, keeping source order and validating aligned iteration counts. |
| [PluginRef runner][plugin-runner] and [operators][plugin-refs] | [Registry and numerical kernels](../backend/pluginref), [custom example](../examples/pluginref) | Per-session binding, optional inputs, output order, Identity, InstanceNormalization, MeanVarianceNormalization |
| [Run script generation][run-script] | [Run plan](../cmd/moontensorcheck/runner_build.mbt) and [replay template](../tools/template/run.mbt) | The generated Python module invokes the native CLI with literal arguments. It needs the CLI at replay time. Polygraphy's generated script calls its Python API directly. |
| [Script templates][templates] | [Template generators](../tools/template) and [CLI](../cmd/moontensorcheck/template.mbt) | Standalone ONNX GraphSurgeon transforms, TensorRT network and builder scripts |
| [Shard hints][hints], [attention patterns][patterns] and [shard][shard] | [CP and TP](../tools/multi_device), [rewrites](../backend/onnx/rewrite.mbt) and [slices](../backend/onnx/slice.mbt) | JSON class tags, graph traversal, collectives, gated MLP and AttentionPlugin projections, packed weights |
| [TRT loader][trt-loader], [profiles][trt-profile], [config][trt-config] and [runner][trt-runner] | [MoonBit TensorRT](../backend/trt), [optional native module](../backend/trt/native) and [CLI](../cmd/moontensorcheck/trt.mbt) | ONNX parser support, engine building, profile selection, timing cache, plugin loading, packed and regular inference |
| [Tactic recorder and replayer][algorithm], [inspection][inspect-tactics] and [differences][diff-tactics] | [Replay data](../backend/trt/tactics) and [selector](../backend/trt/native/selector.hpp) | Exact signed identifiers, tensor layouts, actual SDK choices and offline set differences |
| [Repeat][debug-repeat], [iterative debugging][iterative-debug] and [reduce][debug-reduce] | [Debug sessions](../tools/debug), [graph windows](../backend/onnx/window.mbt) and [CLI](../cmd/moontensorcheck/debug.mbt) | Direct check commands, exit codes, regular expressions, artifacts, iteration replay and two-pass model reduction |
| [Convert][convert] and [ONNX loaders][onnx-loader] | [External tensor slices](../backend/onnx/external.mbt) and [precision conversion](../backend/onnx/fp16.mbt) | ONNX output, dense numeric data, pure MoonBit graph editing and FP32 I/O preservation |
| [SparsityPruner][sparse], [WeightStripper][weight-strip] and [WeightReconstructor][weight-reconstruct] | [Weight discovery](../backend/onnx/weight_paths.mbt), [pruning](../backend/onnx/sparse.mbt) and [proxy weights](../backend/onnx/weightless.mbt) | Dense initializers, 2:4 checks, exclusions, marked payloads and seeded reconstruction |
| [Extract][extract], [insert][insert] and [sanitize][sanitize] | [Graph editor](../backend/onnx/edit.mbt), [dependency analysis](../backend/onnx/dependencies.mbt) and [CLI](../cmd/moontensorcheck/surgeon.mbt) | Immutable top-level edits, inferred or explicit ports, output selection, lexical dependencies and cleanup |
| [FoldConstants][onnx-loader] | [Constant region analysis](../backend/onnx/fold.mbt) and [ONNX Runtime evaluator](../backend/onnxrt/shape.mbt) | Pure numeric operators, static Shape slices, size limits and repeated passes |
| [ONNX loader][onnx-loader] and [inspect model][inspect-model] | [`backend/onnx`](../backend/onnx) | Top-level graph decoding, initializer storage and an offline HTML viewer |
| [`check lint`][lint] | [`lint.mbt`](../backend/onnx/lint.mbt), [CLI](../cmd/moontensorcheck/lint.mbt) | MoonBit structural diagnostics plus optional whole-model inference. Skipped nodes and local sources are explicit. See [limits](GRAPH.md#english) |
| [Raw inputs][orchestrator] and [iteration files][iter-writer] | [Runner capture](../cmd/moontensorcheck/capture.mbt), [tensor packing](../storage.mbt) | One little-endian row-major file per input. Reserve new iteration directories and reject path separators in tensor names. |
| [`BaseRunner`][base-runner] and [`Comparator.run`][orchestrator] | [`backend/base`](../backend/base) | Lazy activation, strict input metadata, warm-up, timings, ordered cached runs and streamed groups |
| [`SessionFromOnnx`][ort-loader] and [`OnnxrtRunner`][ort-runner] | [`backend/onnxrt`](../backend/onnxrt), [`run`](../cmd/moontensorcheck/infer.mbt) | Native C API, file or memory models, execution providers, packed data and numeric results. [Behavior and limits](BACKENDS.md#english) |
| [`comparator/struct.py`][struct] | [`tensor.mbt`](../comparator/tensor.mbt), [`struct.mbt`](../comparator/struct.mbt) | One named set per iteration. The report records status, metadata, statistics and samples. |
| [`RunResults` and `AccuracyResult`][struct] | [`runs.mbt`](../comparator/runs.mbt), [`accuracy.mbt`](../comparator/accuracy.mbt), [`average.mbt`](../comparator/average.mbt) | Runner pairs, ordered iterations, per-sample results and averaged scores. |
| [`Comparator.compare_accuracy`][orchestrator] and [`run_comparison`][run] | [`comparator.mbt`](../comparator/comparator.mbt) | Match names, check dimensions, dispatch comparisons and preserve reference order. |
| [`SimpleCompareFunc`][criterion] and its [elementwise mask][mask] | [`compare.mbt`](../comparator/compare.mbt) | Absolute and relative errors, zero denominators, signed infinities and inclusive tolerances. |
| [Heatmaps and error plots][plots] | [Lazy error views](../comparator/error_view.mbt), [SVG charts](../tools/plot) and [CLI writer](../cmd/moontensorcheck/plots.mbt) | One file per output, iteration, pair and chart type. Stack leading axes and bound the number of cells. Use linear scales, count nonfinite points and keep the peak of each bin. Interactive display flags are unsupported. [Tests](../tests/test_plots.py) capture the actual arrays passed to Polygraphy's renderers. |
| [`comparator/util.py`][stats] | [`stats.mbt`](../comparator/stats.mbt) | One pass computes counts and maxima. Store the first ten failures with zero-based coordinates. |
| [`SimpleThreshold.passed`][threshold] and [reductions][aggregates] | [`reduction.mbt`](../comparator/reduction.mbt) | Independent absolute and relative reductions select the verdict. Diagnostic samples always use the elementwise mask. |
| [Comparison arguments][comparison-cli] | [`tolerances.mbt`](../cmd/moontensorcheck/tolerances.mbt) | Parse the last colon in `NAME:VALUE`. The native CLI rejects empty names and duplicate defaults or names, including duplicates across aliases. `--threshold` also accepts named values for `--metric`. [CLI tests](../tests/test_tolerances.py) cover both pass and fail boundaries. |
| [`_per_output_options`][per-output] and [`value_or_from_dict`][bounds] | [`options.mbt`](../comparator/options.mbt), [`comparator.mbt`](../comparator/comparator.mbt) | Absolute and relative tolerances, modes and quantiles use exact reference names. Global arguments correspond to the upstream empty-string fallback. Unknown names are rejected to surface typos. |
| [Scalar metric functions][scalar] | [`metric.mbt`](../comparator/metric.mbt) | L2, cosine similarity, PSNR and SNR with per-output thresholds. |
| [`Comparator.validate`][validation] | [`validate.mbt`](../comparator/validate.mbt) | One set or a complete run matrix. Run validation supports early termination. Counts and bounded samples extend the upstream boolean verdict. |
| [`json/serde.py`][serde] | [`json/serde.mbt`](../json/serde.mbt) | MoonTensorCheck uses its own [document format](../README.md#input-format). The [Polygraphy adapter](../json/polygraphy.mbt) also reads and writes NumPy-backed run and input files. |

## Compatibility and deliberate differences

| Topic | Behavior |
| --- | --- |
| Operand order | MoonTensorCheck accepts reference first. Polygraphy divides by its second operand, so the test calls it with actual first. |
| Precision | JSON records the source dtype. Export values after rounding in the producer. Both sides of the differential test use float64. |
| Names and shapes | Exact case-sensitive names and shapes by default. [Opt in](MATCHING.md#english) to explicit aliases, Polygraphy's [substring and position rules][names], or equal-volume shape adaptation. Exact names are reserved in automatic mode. Missing, extra and reused candidates cannot silently pass. |
| Elementwise comparison | Either tolerance may pass, including equality. Only a zero denominator is replaced by 2⁻⁵². NaN fails. Matching infinities require explicit opt-in. |
| Single-set validation | NaN checking defaults on. Infinity checking defaults off. The latter uses a finiteness test in 0.53.6, so it rejects NaN even with the dedicated NaN check off. Each invalid element counts once. |
| Empty tensors | Equal empty shapes pass in elementwise mode. For other modes see [aggregate decisions](#aggregate-decisions). MoonTensorCheck reports a zero mismatch ratio and omits diagnostic maxima and coordinates in all modes. |
| Diagnostics | Maxima ignore NaN differences. A tensor with no usable differences has no maximum. The first occurrence wins ties. Counts include all pairs even after the sample limit. |

## Sharding

The [sharding walkthrough](SHARD.md) compares CPU simulations with complete attention and gated MLP outputs. MoonTensorCheck emits nodes in dependency order, drops disconnected attention nodes during fusion and keeps the public output names. In the [oracle tests](../tests/backends/test_shard.py), GraphSurgeon removes disconnected nodes and sorts the upstream CP graph before evaluation. Boundary order in the hint file follows model declaration order. TP follows actual matrix transposes and writes one rank at a time. Each external file is local to a rank.

The [template walkthrough](TEMPLATES.md) separates script generation from execution. No Python import or dynamic plugin load is needed to generate a script. The generated network and builder functions use the TensorRT 10 Python API.

## Ascend extension

[AscendCL](ASCEND.md#english) is a MoonTensorCheck extension to the shared runner interface. The [MoonBit loader](../backend/ascend/loader.mbt) and [runner](../backend/ascend/runner.mbt) follow the same activation and timing conventions as [ONNX Runtime](../backend/onnxrt). The [native bridge](../backend/ascend/acl.c) uses the installed AscendCL library. The [ATC command](../cmd/moontensorcheck/atc.mbt) runs a separate compiler process. This repository distributes neither the CANN toolkit nor its headers.

[Host queries](../backend/ascend/host_tools.mbt) read the physical board via `npu-smi` and the OM build target via ATC. Both are Ascend-specific extensions. The [target checks](ASCEND.md#check-an-a3-or-950-target) run without creating a device context. Their reports cover compatibility checks separately from numerical comparisons.

[CPU tests](../tests/native/check_ascend.sh) exercise the ABI with a test double and check declarations against the installed SDK when available. A [device example](../examples/ascend/smoke.sh) covers ATC, dynamic output shapes and a saved reference. [Polygraphy parity](../examples/ascend/check_polygraphy.py) concerns saved numerical results. Model execution is handled by CANN.

## TensorRT boundary

[ONNX parser settings](TENSORRT.md#onnx-parser-flags) adapt [NetworkFromOnnxBase][trt-loader]. The [MoonBit parser options](../backend/trt/parser.mbt) resolve compatibility before inspection and building. The [C++ adapter](../backend/trt/native/parser.hpp) reads the initial mask, applies the final InstanceNormalization override and checks the SDK result. The [template test](../tests/test_trt_parser.py) exercises the same order without an SDK.

[Builder controls](TENSORRT.md#builder-controls) map selected [CreateConfig][trt-config] arguments to an immutable [MoonBit snapshot](../backend/trt/controls.mbt). The [native dispatcher](../backend/trt/native/controls.hpp) verifies each requested setting through the TensorRT 10 SDK and returns the accepted settings as build metadata. A missing field in the response to a request with controls fails before the caller saves the engine. The [editable template](../tools/template/config.mbt) applies the same flags and preserves the difference between omitted and empty tactic sources.

The [C interface](../backend/trt/mtc_trt.h) isolates optional CUDA and TensorRT dependencies. MoonBit holds the checked runner contract, options, I/O and replay parsing. The C++ module owns the runtime, engine, context, pinned and device memory. All buffers are released by session close. An ABI check and idempotent finalizer handle mismatched or unavailable modules. A regular native build needs no SDK headers.

The [hardware walkthrough](TENSORRT.md) covers SDK versions, profiles, precision flags, plugin trust and testing. The [runner benchmark](../benchmarks/runner.py) includes CPU transfers. [Tactic tests](../tests/test_tactics.py) check integer identifiers that differ beyond binary64 precision. Polygraphy compatibility uses TensorRT 10's legacy algorithm selector only on request. Inspector layer JSON has a different schema from the builder's replay files.

[Calibration][calibrator] uses a [MoonBit feed](../backend/trt/calibration.mbt) and [native callbacks](../backend/trt/native/calibration.cpp) for four TensorRT 10 algorithms. ABI 4 lends binary batches only until the synchronous build returns. Cache headers, duplicate scales, last-profile dimensions and shape values are checked. See the [calibration walkthrough](CALIBRATION.md) and [cross-tool tests](../tests/accelerators/test_calibration.py).

## Iterative debugging

[Repeated builds][debug-build] and [precision search][debug-precision] share the [iteration engine](../tools/debug) and [TensorRT CLI](../cmd/moontensorcheck/debug_trt.mbt). [Hardware tests](../tests/accelerators/test_debug_trt.py) compare the selected layer with Polygraphy. The native search counts eligible layers only, starts by checking the unmodified precision settings and always revalidates with a fresh build. Engine creation errors stop the command. [Examples and constraints](ENGINE_DEBUG.md) include the supported options.

[Repeat tests](../tests/test_debug.py) exchange `IterationContext` records in both directions with Polygraphy. [Reduction tests](../tests/backends/test_reduce.py) compare a numeric failure and load both linear and bisect replays. The native search preserves all live edges at a cut. Upstream selects the boundary node's ports, so only reuse matching candidates. An upstream record lacks the native change detector. Always use the same model and check.

Bisection follows upstream midpoint rounding and uses extra keys to check the original model and the first output. Additional fresh checks confirm the failing and optional passing graphs before saving. Regex matching uses MoonBit syntax. Replay files are opt-in. The [walkthrough](DEBUG.md) covers limits and command arguments.

## ONNX Runtime sessions

The [session arguments][ort-args] supply the two priority flags and four graph optimization levels. [SessionFromOnnx][ort-loader] resolves names before creating a session. [MoonBit](../backend/onnxrt/providers.mbt) keeps exact matches and case-insensitive fragments in runtime order. It rejects duplicate entries and extra text wrapped around a provider name. Repeated singular `--provider` flags still create separate runners.

The [C bridge](../backend/onnxrt/ort.c) uses the same loaded library for discovery and ordered registration. CUDA, TensorRT and CANN use provider-specific options. Other accelerators need support in the runtime's generic registration API. [Tests](../tests/backends/test_ort_priority.py) compare saved Polygraphy outputs across all four graph optimization levels. [CANN verification](BACKENDS.md#onnx-runtime-cann) separates package and device coverage.

## ONNX conversion

[OnnxFromTfGraph][onnx-loader] supplies the default opset (11) and optimization order. The [TensorFlow adapter](../backend/tf/export.py) adds explicit port aliases and checks the serialized graph before returning it. An [engine conversion](FRAMEWORKS.md#build-a-tensorrt-or-tensorrt-rtx-engine) uses the same in-memory model. TensorRT receives a ModelProto directly and the separate RTX process receives a binary attachment. Use a file for models with external weights.

`--fp-to-fp16` uses a shared cast for each boundary between an FP32 and FP16 region. The externally visible tensor retains its previous name. An intermediate that is also a graph output can still feed other FP16 nodes directly. With Polygraphy 0.53.6 and onnxconverter-common 1.16.0, the [changed graph](../examples/onnxrt/generate.py) instead feeds the public FP32 value into ReduceSum with a declared FP16 result. ONNX 1.24.0 full checking and ONNX Runtime 1.32.0 reject that graph. The [tests](../tests/backends/test_fp16.py) check this branch against explicit expected values and compare a single-output matrix with the upstream converter.

The external data reader and writer share the graph codec. The reader uses bounded file slices. The writer recognizes both raw bytes and repeated scalar fields. The size threshold counts payload bytes. Shape-control values such as axes stay in the graph so readers can infer shapes before opening an external data file.

The [ONNX save and load flags][onnx-file-args] select one external file, numbered files or structure-only input. [The layout planner](../backend/onnx/external.mbt) uses an explicit prefix and a stable index for separate files, avoiding filesystem paths derived from model-supplied tensor names. [The writer](../cmd/moontensorcheck/graph_files.mbt) opens files exclusively and removes new outputs on failure. Existing destinations are preserved. Structure-only edits keep relative locations and disable implicit runtime shape inference. [Interoperability tests](../tests/backends/test_external_layout.py) cover both directions of exchange.

### ONNX shape inference

Polygraphy's [ONNX shape loader][shape-loader] allows ONNX schema inference even when its runtime-specific inference path is unavailable. The [CLI adapter](../cmd/moontensorcheck/graph_inference.mbt) runs `onnx.shape_inference.infer_shapes_path` in isolated Python only on request. It passes temporary filenames as separate arguments and reports failures to the caller. Native probing stays the default. `--no-shape-inference` skips inference entirely.

Changing graph inputs can invalidate declarations elsewhere. [The portable editor](../backend/onnx/edit.mbt) clears derived dimensions while preserving input aliases, dense initializer shapes, types and descriptions. [Regression tests](../tests/backends/test_static_shapes.py) cover stale annotations, external weights and missing runtimes. [The benchmark](../benchmarks/shape_inference.py) compares static inference with execution-based probing on the same graph.

### Runtime shape specialization

Polygraphy's [fallback inference][shape-fallback] executes feed zero. [Sanitize][sanitize] collects layer metadata and [extract][extract] requests boundary tensors, giving explicit user metadata priority. MoonTensorCheck keeps execution opt-in with `--force-fallback-shape-inference`. The [sample reader](../cmd/moontensorcheck/shape_sample.mbt) accepts generated inputs, saved samples or a trusted loader. It skips script lookahead and requests one row from indexed files.

The [native implementation](../backend/onnxrt/shape.mbt) uses a temporary graph with stale output and intermediate declarations removed. It reads the runtime shapes directly from the resulting OrtValues and annotates the original graph, preserving output order and docstrings. The runtime still allocates the requested activations. [Tests](../tests/backends/test_fallback_shapes.py) cover varying lengths for the same input shape. The [Iris example](../examples/integrations/python/specialize_iris.py) checks a real scikit-learn export, where a repeated import of the same opset version now produces a lint warning. Conflicting versions remain errors.

### Partitioned constant folding

The [sanitize options][fold-args] select independent or recursive constant evaluation. The [portable planner](../backend/onnx/fold.mbt) groups sibling outputs and uses a queue to visit each failed producer's constant inputs at most once per pass. It retains the existing strict single-probe behavior when no partitioning option is set. The [native adapter](../backend/onnxrt/shape.mbt) checks provider registration before evaluating partitions. [Tests](../tests/backends/test_fold_partitions.py) compare valid outputs against Polygraphy and exercise an out-of-range Gather on CPU.

### Data-dependent sizes

[SetUpperBound][onnx-loader] adds a Min on a tensor that controls output size. [Discovery][onnx-dds] looks for the first appearance of a symbolic dimension or an unknown rank in topological order. A graph input, initializer, standard Constant or existing Min does not become an automatic target. An explicit name can also select another top-level node output.

The [MoonBit implementation](../backend/onnx/upper_bound.mbt) inserts Min immediately after its producer and keeps the result name. The cap has the tensor's own element type and broadcasts from a scalar or a one-element vector. This avoids implicit int64 constants on int32 or floating outputs. An int64 limit stays in binary integer form, including values beyond the exact integer range of a double. A floating limit must be exactly representable within the safe integer range. Invalid targets, missing types and unsupported opsets fail before any output is written. See the [worked example](GRAPH.md#limit-data-dependent-sizes) for the effect on consumers.

## Structured sparsity and weightless graphs

The [pruner](../backend/onnx/sparse.mbt) compares magnitude bits of float32, float16 and bfloat16. Equal magnitudes lose earlier positions first. Already sparse groups remain unchanged. Polygraphy 0.53.6 uses fixed positions for raw bfloat16, so the [tests](../tests/backends/test_sparse.py) use an independent stable sort for that format. The native implementation uses the actual ONNX permutation and batch rank and skips conflicting uses of a shared weight.

Stripping removes both typed protobuf fields and raw bytes. It targets initializer operands of MatMul, Gemm, Conv and ConvTranspose, plus large data operands of Gather, Slice and custom-domain nodes. Cast, identity, transpose and quantization chains are followed. Unknown operators, small shape tensors and uint8 initializers may remain. The operation is unsuitable for sanitizing a model for disclosure. The `TRT_WEIGHTLESS/` and `TRT_WEIGHTLESS/SPARSE_2_4` markers replace the selected tensor docstrings. Reconstruction removes these markers and uses a seeded standard normal stream. The tests verify both directions of interchange with Polygraphy.

## TensorRT-RTX

The optional [TensorRT-RTX backend](RTX.md#english) follows the pinned [CreateConfigRTX][rtx-config] target selection and uses the installed SDK in a dedicated worker. Explicit target lists and current-device targeting are mutually exclusive. The CLI makes backend selection explicit with `--rtx` or the `.rtx` extension and leaves the standard TensorRT SDK in its own process. Engine bytes are SDK-specific. The [interoperability tests](../tests/rtx) compare actual bindings, profiles, shapes and results rather than requiring deterministic plan bytes. TF32 is off by default in MoonTensorCheck. The `--tf32` flag keeps the SDK default enabled.

## JSON decoding

For documents of at least 4096 UTF-16 code units, the [dense reader](../json/dense.mbt) tries to decode flat data arrays directly into numeric buffers. The core JSON decoder still parses the metadata and checks duplicate keys. An escaped key, unrelated data array, unexpected token or invalid metadata sends the original text to the general reader, preserving error details. Both paths call `from_tensors` for names, shapes and dtypes.

The [decimal converter](../json/number.mbt) accepts only tokens already checked against JSON number syntax. Exact operands use one division. When the significand or divisor is too large, the converter brackets the scaled result using a 64-bit reciprocal. It uses a result only if both endpoints round to the same double. Ambiguous cases, longer numbers and exponents outside the supported range use the standard converter. [Cross-backend tests](../json/dense_wbtest.mbt) check binary64 bit patterns against core JSON, including signed zero.

## Aggregate decisions

Use `compare_stat` or `--check-error-stat` to select the default mode. The original `compare` and `compare_named` stay elementwise. In aggregate modes `stats.decision` stores the selected mode, optional quantile, both measured errors and the verdict. Each output uses its effective named or global bounds. Missing names and shapes that cannot be aligned under the chosen policy fail before numerical comparison.

The CLI and library resolve the following options independently. A named setting takes precedence over the global value. Changing a mode never resets an explicitly supplied tolerance.

| CLI override | MoonBit map | Fallback |
| --- | --- | --- |
| `--atol-for NAME N` | `atol_by_name` | `--atol` or 1e-5 |
| `--rtol-for NAME N` | `rtol_by_name` | `--rtol` or 1e-5 |
| `--check-error-stat-for NAME MODE` | `check_error_stat_by_name` | `--check-error-stat` or elemwise |
| `--error-quantile-for NAME Q` | `error_quantile_by_name` | `--error-quantile` or 0.99 |

The default quantile is valid when the global mode or a named mode is `quantile`. A named quantile requires that output's effective mode to be `quantile`. For example, switching an output to `elemwise` drops the inherited quantile and omits `stats.decision`. The [parity suite](../tests/test_polygraphy.py) exercises all 25 combinations of the five modes on two outputs listed in different orders.

The oracle is Polygraphy 0.53.6 with NumPy 2.5.5 and float64 inputs. The table shows the scalar returned for **each** error channel on an empty tensor. Diagnostic maxima are still omitted.

| Mode | Reduction | Empty result | Empty verdict |
| --- | --- | --- | --- |
| elemwise | All pairs meet at least one bound | No scalar | Pass |
| max | Largest error, propagating NaN | 0 | Pass |
| mean | Float32 conversion, pairwise addition and rounded mean | NaN | Fail |
| median | Middle value or average of two central values | 0 | Pass |
| quantile | Linear interpolation at `(n - 1) * q` | +Infinity | Fail |

- NaN propagates through each scalar reduction independently. A NaN channel cannot satisfy its bound. Diagnostic maxima skip NaN, so they can differ from the decision even in max mode.
- Matching infinities with `equal_inf=true` give zero errors. An isolated infinite error can leave a finite median. Quantile interpolation follows NumPy’s nearer-endpoint formula, including IEEE operations at exact ranks. For errors `[0, +Inf]`, q=0.25 gives +Inf and q=0.5 gives NaN. To reject all nonfinite inputs regardless of the statistic, run standalone validation with `check_inf=true`.
- The mean follows the pinned NumPy default buffer size of 8192 and eight-lane pairwise summation. Other array backends or different reduction orders may round differently at a threshold. The differential tests include lengths around 8, 128 and 8192, plus a one-third rounding boundary. The [cross-backend regression test](../comparator/reduction_test.mbt) checks exact float32 results and verdicts at and just below each bound.
- For up to 65,536 values per channel, [rank selection](../comparator/select.mbt) partitions each private buffer in place. A work budget limits partitioning before sorting the remaining interval. For larger tensors, [bounded selection](../comparator/order.mbt) refines the required ranks using 16 bits at a time. Nonnegative IEEE errors sort in unsigned bit order. A rank pair crossing a bucket boundary uses the maximum below the cut and the minimum above it. Candidate storage stays bounded by 65,536 doubles per channel, plus fixed-size histograms. No values are rounded into buckets. The original input tensors still occupy memory. Additional passes trade bandwidth for bounded workspace.

## ONNX tensor files

The [standalone tensor reader and writer](TENSORPROTO.md#english) extend the data commands for interoperability with ONNX test cases. The format follows [ONNX TensorProto](https://github.com/onnx/onnx/blob/v1.24.0/onnx/onnx.proto#L608-L806). The same MoonBit wire decoder reads initializer payloads and individual files. [Cross-checks](../tests/backends/test_tensorproto.py) use ONNX's tensor helpers and an ONNX Runtime session. A `.pb` file carries one tensor, while a Polygraphy JSON file can preserve runners and iterations.

[`data import-onnx`](TENSORPROTO.md#import-a-model-test-directory) groups files like [ONNX Runtime's test directory helper](https://github.com/microsoft/onnxruntime/blob/fab30a46491a40f5e4c968b80e8a59acbbb91b53/tools/python/ort_test_dir_utils.py#L112-L192). Numeric sorting keeps each input and reference together. With `--polygraphy`, the resulting input and reference files follow [IterationWriter][serde] and [RunResults.load_streaming][struct]. The [round-trip tests](../tests/backends/test_onnx_cases.py) also exercise `StreamingDataLoader` with a real ONNX Runtime session.

[`data export-onnx`](TENSORPROTO.md#export-an-onnx-test-directory) restores dense test directories for the upstream [ONNX Runtime reader](https://github.com/microsoft/onnxruntime/blob/fab30a46491a40f5e4c968b80e8a59acbbb91b53/tools/python/ort_test_dir_utils.py#L168-L270). Both formats use the same [replay code](../cmd/moontensorcheck/replay.mbt) as live inference. The [MNIST verification](../examples/integrations/onnxruntime-mnist/verify_roundtrip.py) runs the original test helper from the pinned source cache without applying the integration patch.

## NumPy arrays

The [NumPy adapter](../numpy) is implemented in MoonBit. `load_npy` and `load_npz` accept byte views and return validated `Tensors`. `save_npy` writes one tensor and `save_npz` writes a set. All four raise the library input error for unsupported data. The [differential tests](../tests/test_numpy.py) use actual NumPy files in both directions.

- The reader supports NPY 1.0, 2.0 and 3.0, both byte orders, C and Fortran layouts, scalars and empty dimensions. It treats native-order descriptors as little-endian on the supported platforms. Numeric headers are limited to 1 MiB and 64 dimensions. The payload length must match the checked shape exactly. Object arrays, pickle, complex and structured dtypes are rejected.
- Numeric storage includes booleans, IEEE binary16/32/64 and signed and unsigned 8/16/32/64-bit integers. Integer data must fit its declared range and ±(2⁵³ − 1) because the comparator stores binary64. Booleans use numeric 0 and 1 in tensor JSON. Only JSON and memory support `bfloat16`. A raw two-byte void field does not identify that dtype.
- Writing NPY stores the declared precision, which can round values or produce an infinity. Binary16 rounds directly from binary64 with ties to even. The writer uses C order, little-endian encoding and a 64-byte aligned header. A standalone array has no name. The CLI assigns `array` and the library accepts `name`.
- NPZ uses the MoonBit core ZIP package in memory, with at most 65,535 entries and 256 MiB of uncompressed NPY members by default. Adjust `max_entries` and `max_uncompressed_bytes` in the library for larger trusted inputs. Decoded Double arrays require additional memory. Member order is preserved. Each member must end in `.npy` and yield a unique nonblank name. Writers accept relative names without drive prefixes, backslashes, empty components, `.` or `..`. No archive member is extracted to disk.

## Scalar metrics

`compare_metric` compares equal shapes by exact name. `metric` selects the formula. `threshold` sets the global bound and `threshold_by_name` overrides individual outputs. All bounds must be finite, L2 requires a nonnegative limit and cosine requires a value in [−1, 1]. Scores are computed in float64 with bounded, pairwise accumulators. Floating-point exponentiation and logarithms can differ in the last bits across platforms.

| CLI metric | Default test | Notes |
| --- | --- | --- |
| `l2` | distance ≤ 1e-5 | Square root of summed squared differences. Equal empty tensors score 0. |
| `cosine` | similarity ≥ 0.997 | Dot product divided by the product of norms. Two zero vectors score 1, a single zero vector scores 0. |
| `psnr` | score ≥ 30 dB | 20 log₁₀(peak) − 10 log₁₀(MSE). Use the reference maximum, falling back to 1 if nonpositive. |
| `snr` | score ≥ 20 dB | 10 log₁₀(mean reference power / MSE). A zero signal with positive noise scores −∞. |

Both dB metrics return +∞ for zero MSE and NaN for empty inputs. A NaN score always fails. A zero vector can trigger cosine's zero-norm rule even when its partner contains nonfinite values. Use validation with `--check-inf` when inputs must be finite. The [metric tests](../tests/test_metrics.py) pass reference first to the upstream metric functions. This differs from the operand order needed by `SimpleCompareFunc`.

[LPIPS](PERCEPTUAL.md) is a separate learned metric. The portable `compare_lpips` callback and optional native `@lpips.Scorer` use an inclusive maximum of 0.1 by default. The static local ONNX graph runs in float32. It concatenates the two batches for the AlexNet feature extractor, separates each of five normalized feature maps, weights squared differences and averages spatial dimensions and batch. Failed scoring is an input error. The CLI accepts `--metric lpips` for files, model runs and saved scores.

## Ranking

[`top_k`](../comparator/postprocess.mbt) adapts [TopKPostprocessFunc][topk] and the NumPy stable descending order. The original outputs stay available. `k_by_name` and `axis_by_name` override the global settings. Use a global `k=0` to keep unlisted outputs. Nonzero K is clamped to the axis length. Ties retain input order, including signed zeros. NaNs sort last. A bounded heap retains K indices using O(K) workspace per row. Output indices are signed int32 values, which fit every valid axis length. The JSON reader rejects fractions, nonfinite values and out-of-range int32 inputs.

[`compare_indices`](../comparator/indices.mbt) follows [IndicesCompareFunc][indices]. Matching shapes are required before optional Top-K. Each final-axis row compares the first `max(0, width − tolerance)` reference positions. An exact hit at the same position wins. Otherwise, the first occurrence anywhere in the candidate row must be within tolerance. Rows are independent. Scalars have no rank axis and are rejected. `--index-tolerance-for NAME N` overrides the global integer tolerance. The report includes the compared shape, number checked and up to ten failures with the observed rank if present. [Tests](../tests/test_ranking.py) compare indices and verdicts against the pinned NumPy backend, including empty dimensions and repeated values.

## Run results

A [run document](../examples/runs/three.json) contains `runners` in execution order. A runner has a nonblank `name` and nonempty `iterations`. Each iteration has `outputs` in the ordinary tensor document format and an optional finite, nonnegative `runtime` in seconds. Tensor shapes can vary by iteration. Materialized runs require equal iteration counts so no tail is silently ignored. Duplicate runner names are allowed. Runner **indices** identify pairs and preserve order through `split` and `concat_runs`. Postprocessing returns new results and retains the original runtimes.

```moonbit
fn check_runs(text : String) -> @mtc.AccuracyResult raise @mtc.InputError {
  let runs = @mtc.parse_runs(text)
  @mtc.compare_accuracy(
    runs,
    comparisons=[(0, 1)],
    compare_func=(a, b) => @mtc.compare_metric(a, b, metric="l2", threshold=0.1),
    check_average=true,
  )
}
```

A default run compares each adjacent pair in each iteration. An explicit pair places the reference first. The report preserves pair order and per-sample checks. `first_pair` indexes the reported pairs. `first_iteration` is zero-based and omitted for averaged verdicts. `--fail-fast` stops after a failing pair within an iteration. Later pairs can have zero evaluated samples. The `matched`, `mismatched` and `total` counters cover evaluated samples only.

`--check-average` averages each scalar score across iterations, with equal weight per appearance of an output. For max, mean, median and quantile modes, the absolute and relative reductions are averaged independently. Either mean can pass its bound. This differs from concatenating tensor data or counting the fraction of matching samples. The flag requires consistent thresholds and comparable outputs, and rejects elementwise checks, index comparisons, shape or name mismatches and early termination. The [run tests](../tests/test_runs.py) use the pinned `Comparator.compare_accuracy`, `AccuracyResult.stats`, `average_results` and `Comparator.validate` as oracles.

[Iteration directories](WORKFLOWS.md#compare-a-directory-of-saved-iterations) follow [IterationWriter][serde] and [RunResults.load_streaming][struct]. The [MoonBit evaluator](../comparator/stream.mbt) retains paths and diagnostics across batches. Files can contain multiple iterations. The CLI validates the active file and skips later files after a fail-fast verdict. The [native index](../json/reader) scans byte ranges for individual iterations and checks that the number and order of the placeholders match the run matrix. An unrelated object at the same depth forces the general decoding path. The [iteration decoder](../json/iteration.mbt) shares the tensor validators with materialized runs. See the [memory limits and random access example](INDEXED_RUNS.md#english). Python sorts path names by Unicode scalar value, so the CLI explicitly uses that order for variable-width and supplementary characters. [The tests](../tests/test_streaming.py) exercise both directions using the upstream reader and writer.

[Joint checks](MULTI_COMPARE.md#check-finite-values-and-accuracy-together) combine [validation][validation] and [accuracy comparison][orchestrator] in one [sample loop](../comparator/stream.mbt). Unlike Polygraphy's streaming CLI, which aborts immediately on a nonfinite sample, MoonTensorCheck retains that sample's diagnostics and follows the explicit `--fail-fast` option. Validation covers all postprocessed runners, even when only one pair contributes scores.

## Input metadata and replay

`parse_metadata` and `from_feed_dict` construct [ordered input metadata](../common/metadata.mbt) corresponding to [TensorMetadata and BoundedShape][metadata]. A [specification](../examples/inputs/metadata.json) has a name, dtype and shape. It can also include a docstring and full min/max shapes. An unnamed dynamic dimension is encoded as -1. The reader also accepts null. A string symbol binds matching extents across inputs. The resolver intersects the bounds for shared symbols, validates every explicit override, then tries a minimum, a maximum and finally one.

The [loader](../data/loader.mbt) follows [DataLoader and ArraySampler][loader] with two CPU sampling modes. Its independent MoonBit [MT19937 sampler](../data/sampler.mbt) starts a new sequence using seed + iteration and visits inputs in metadata order. It matches NumPy RandomState's 53-bit floating samples and buffered integer sampling. Ranges must be finite and fit the requested dtype. For shape tensors use explicit `--values`.

The [Torch mode](../data/torch_sampler.mbt) reuses the same random stream and implements the conversion to PyTorch 2.16 CPU values in MoonBit. As in Polygraphy 0.53.6, floating inputs use the unit interval even with custom bounds. Half precision can round up to one, which the CPU sampler maps to zero. Integer sampling consumes one word for widths below 2^28 and two otherwise. [Framework tests](../tests/frameworks/test_sampler.py) compare supported combinations with Polygraphy and also check unsigned integers and booleans directly against PyTorch. This mode returns native CPU tensors. CUDA generator sequences are outside its scope.

The [Polygraphy loader CLI][loader-cli] maps to [`--data-loader-script`](INPUT_SCRIPTS.md#english) and the optional native [`data/script`](../data/script/loader.mbt) package. The interpreter imports only explicitly selected, trusted Python code. The binary worker protocol distinguishes an empty input mapping from the end of a stream. The CLI looks ahead one sample to align streamed comparisons. `--load-inputs` continues to accept data files only.

[Output callbacks](OUTPUT_SCRIPTS.md#english) receive the ordered arrays, runner name and runtime exposed by [IterationResult][struct]. The [comparison stream](../comparator/stream.mbt) visits each runner once per sample before comparing the selected pairs. A callback may be a function, a callable instance or a no-argument functor class. The adapter implements the [script loading protocol][invoke-script] with one module import and one instance of each class per worker. NumPy-only scripts receive a compatible ordered mapping. Scripts that import Polygraphy can use the upstream iteration type.

The [adapter](../comparator/script/adapter.py) accepts booleans and six concrete Polygraphy score classes with their matching threshold types. It extracts numeric fields and the stored elementwise verdict. MoonBit [decodes](../json/accuracy.mbt) these fields through the saved-score reader and [constructs checks](../comparator/saved.mbt) in callback order. Averages require a callable `thresholds_for` and consistent per-output scores across iterations. [Boolean tests](../tests/test_output_scripts.py) and [score tests](../tests/test_script_scores.py) compare named results with both upstream CLI execution and the upstream reader.

[Cached inputs](../data/cache.mbt) are immutable. `input_cache` accepts datasets and a runner index for run outputs. Calling `adapt` returns a new cache. Its `mapping` maps target names to source names. Every source must be used once. Permutations specify source axes in target order. Row-major reshaping preserves element count. A cast to an integer requires an integral, representable value. Finite float overflow is rejected. The CLI returns 1 for a mismatched feed and 2 for malformed input or options. [Workflow examples](WORKFLOWS.md#generate-and-reuse-inputs) and [cross-runtime tests](../tests/test_loader.py) cover generation, replay, shared dimensions and conversions.

## Saved accuracy

The [script threshold adapter](OUTPUT_SCRIPTS.md#reuse-a-threshold-rule) implements the selection step in the [upstream accuracy tool][accuracy-tool]. It sends output names to the worker in order of first appearance. The [recheck implementation](../comparator/reevaluate.mbt) validates a complete set of per-output thresholds for the selected metric family. It rejects ambiguous matches and keeps the aggregation mode unless the caller overrides it. [CLI parity tests](../tests/test_script_thresholds.py) set the aggregation explicitly and compare exported scores, thresholds and decisions.

The [library API](../accuracy.mbt) and [check accuracy command](WORKFLOWS.md#change-thresholds-without-loading-tensors) adapt [AccuracyResults.reevaluate][struct] and [the upstream check tool][accuracy-tool]. `saved_accuracy` strips tensor metadata and examples from an in-memory report. `parse_accuracy` accepts a native report or an upstream `AccuracyResult` or `AccuracyResults` object. `reevaluate` builds a new report, recomputes each decision and then aggregates the selected scores. It keeps unspecified thresholds and the saved aggregation mode. Each call selects one criterion. The CLI can [recheck several in order](MULTI_COMPARE.md#english) with independent thresholds. Unknown names and ambiguous selections are errors.

`--save-accuracy-results` creates a new [Polygraphy document](../json/accuracy_writer.mbt). This format identifies runners by unique names. Re-import assigns indices in order of first appearance. Use a native report to preserve numeric positions and duplicate runner names. As in Python, the Polygraphy encoding may contain bare `NaN` and `Infinity`. Native reports use quoted values. The [reader](../json/accuracy.mbt) only recognizes explicit result types and preserves escaped names.

For simple comparisons, `--save-accuracy-results` enables `collect_stats=true`. Max, mean and median are computed from the same errors, plus the requested quantile if selected. This needs two temporary arrays per output for rank selection. A default native report contains only the requested statistic and diagnostics. Its maxima are reused when they determine the exact scalar maximum. Polygraphy records a quantile's value without its level. A new level requires raw outputs.

Saved numeric L2, cosine similarity, PSNR, SNR and LPIPS values can be rechecked. A missing metric, shape failure, rank verdict, incomplete run or elementwise criterion cannot be re-thresholded. A saved elementwise report can still be evaluated using a recorded scalar statistic. Rechecks omit element counts and samples because these depend on the original raw data. [Differential tests](../tests/test_accuracy.py) exercise upstream serialization, the real CLI, nonfinite values and reduction boundaries.

[Inspecting a saved comparison](WORKFLOWS.md#inspect-inputs-and-saved-scores) uses every criterion and the original bounds. `inspect_accuracy` derives scalar decisions from stored scores and preserves elementwise and bare boolean verdicts. Each pair's `matched` and `mismatched` counts refer to individual samples even when its `passed` field comes from averages. Inconsistent bounds or missing scores cannot be averaged. The JSON output groups criteria under `comparisons` and uses `kind: "accuracy"`. An inspection reads the complete saved score file, even with the default first-sample preview.

## Data commands

`parse_runs` accepts native run documents and [Polygraphy RunResults][struct] backed by NumPy arrays. `polygraphy_json` produces a file readable by `RunResults.load`. The adapter handles IterationResult, LazyArray and ndarray records with Base64 NPY payloads. It validates runner names and preserves missing runtimes as JSON null in Polygraphy files. It does not deserialize Python objects, torch archives, or legacy Latin-1 payloads. Converting to Polygraphy applies the declared storage dtype. Original JSON may contain more precision.

Use the [data API](../data.mbt) for a single tensor set, a native `{"inputs": [...]}` document, a Polygraphy sequence of input dictionaries, or multiple runners. `data convert` writes native JSON by default. Add `--polygraphy` for the upstream encoding. Select a runner and iteration by zero-based index to write an NPZ or a single-tensor NPY. All commands create new output files.

| Command | Purpose | Policy |
| --- | --- | --- |
| `data concat A B -o samples.json` | Append iterations | Plain inputs and results stay separate. Run matrices must agree on runner order and names. |
| `data join A B -o runs.json` | Compare runners from different files | Preserve runner names or use paths as labels for plain inputs. Require aligned iteration counts. |
| `data split A -o dir` | Write one numbered file per iteration | The destination must be new or empty. Add `--polygraphy` for NumPy JSON. |
| `data merge A B -o inputs.json` | Combine tensors within each iteration | Each runner contributes one input stream. Lengths must match. Duplicate names fail unless `--overwrite` explicitly selects the last value. |
| `inspect data FILE_OR_DIR --all --histogram` | Summarize input or output tensors | Show the first input or each runner's first iteration by default. Only finite values contribute to the ten bins. |
| `inspect data SCORES.json --all` | Inspect saved criteria without a model | Read native or Polygraphy accuracy files. A valid report exits with 0 even when a score failed. |

The native [file reader](INDEXED_RUNS.md#replay-a-single-file-of-inputs) extends [Polygraphy streaming][streaming-loader] to large single files. `open_data_index` also supports empty input dictionaries and preserves the dataset variant. `open_index` accepts run matrices only. Each indexed read validates its own payloads. The CLI validates the active file before publishing a selected row or completing a split. Cached inference and whole-document conversion still retain data in memory.

`data_inspector` consumes individual input sets, feed lists or aligned runs. It rejects mixed directories. Visible JSON files are sorted by Unicode scalar value. Tensor previews use the existing flat prefix of 16 values with `-s`, or `-n N` for an explicit count. Polygraphy's NumPy display instead takes values from both edges of each dimension. Here `--line-width` wraps the flat text preview between numbers. JSON previews keep numeric array order.

The [pinned merge implementation][merge] repeats a single mutable dictionary when allocating rows. With two streams containing distinct samples 1, 2 and 3, version 0.53.6 writes the final sample three times. MoonTensorCheck keeps each sample independent. [Interoperability tests](../tests/test_data.py) compare each row to a separate upstream merge and run the complete upstream concat command. They also round-trip names, values, order, precision and timings through the real Polygraphy reader.

For large saved outputs, `parse_runs_bytes` and `parse_data_bytes` pass unescaped array payloads directly to the [byte decoder](../json/payload.mbt). The [scanner](../json/packed.mbt) preserves the structural JSON and rejects ambiguous keys. Array counts, order, binary headers and shapes are checked. Unusual encodings return to the ordinary reader. [Boundary tests](../json/packed_wbtest.mbt) exercise padding, Unicode, corrupt data, repeated keys and fallback behavior.

## Single-set validation matrix

Polygraphy 0.53.6 implements `check_inf` with `isfinite`. The table shows the verdict for a tensor containing only the indicated value. Finite values always pass.

| `check_nan` | `check_inf` | NaN | +Inf or −Inf |
| --- | --- | --- | --- |
| false | false | Pass | Pass |
| true (default) | false (default) | Fail | Pass |
| false | true | Fail | Fail |
| true | true | Fail | Fail |

The [MoonBit regression test](../ecosystem_test.mbt) isolates a single NaN so that an infinity cannot mask the verdict. The [Polygraphy tests](../tests/test_polygraphy.py) compare all four flag combinations with real `RunResults` for NaN, infinity and mixed outputs.

## How to verify a change

1. Add a small hand-computed case to [the comparator tests](../comparator/compare_test.mbt). Use exactly representable values for threshold boundaries.
2. Run [the CLI tests](../tests/test_cli.py) for file, name, schema and exit-code behavior. These tests only use the Python standard library.
3. Run [the differential tests](../tests/test_polygraphy.py) for shape and numerical behavior. They check whole tensors, then request individual Polygraphy verdicts to derive mismatch counts and sample indices. Maxima are checked where the upstream metric is defined.
4. When updating Polygraphy, review its comparison and name-matching code, refresh the version and links here, and explain any changed expectations. Keep the [Apache-2.0 license](../LICENSE), upstream attribution and modification notices with adapted code.

See [CONTRIBUTING.md](../CONTRIBUTING.md) for the commands.

[revision]: https://github.com/NVIDIA/TensorRT/commit/98adec82349b3ae22aa3f753d733b9a1a84d497d
[version]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/__init__.py
[struct]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/struct.py
[orchestrator]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/comparator.py#L555
[run]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L580
[criterion]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L965-L990
[mask]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L1022-L1027
[plots]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/util.py#L224-L461
[stats]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/util.py
[metadata]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/common/struct.py
[loader-cli]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/args/comparator/data_loader.py
[loader]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/data_loader.py
[accuracy-tool]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/check/subtool/accuracy.py
[serde]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/json/serde.py
[names]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/util/util.py#L55-L77
[bounds]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/util/util.py#L147
[per-output]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L898-L907
[validation]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/comparator.py#L834
[threshold]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L108-L139
[aggregates]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L990-L1027
[scalar]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L1272-L1593
[topk]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/postprocess.py#L36-L74
[indices]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L1162-L1271
[merge]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/data/subtool/merge.py#L61
[base-runner]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/base/runner.py
[ort-args]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/args/backend/onnxrt/loader.py#L37-L55
[ort-loader]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/onnxrt/loader.py
[ort-runner]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/onnxrt/runner.py
[shape-loader]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/onnx/loader.py#L573-L717
[shape-fallback]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/args/backend/onnx/loader.py#L166-L221
[onnx-file-args]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/args/backend/onnx/loader.py#L295-L479
[fold-args]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/surgeon/subtool/sanitize.py#L37-L156
[onnx-loader]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/onnx/loader.py
[inspect-model]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/inspect/subtool/model/model.py
[lint]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/check/subtool/lint.py
[extract]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/surgeon/subtool/extract.py
[insert]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/surgeon/subtool/insert.py
[sanitize]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/surgeon/subtool/sanitize.py
[sparse]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/sparse.py
[weight-strip]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/surgeon/subtool/weight_strip.py
[weight-reconstruct]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/surgeon/subtool/weight_reconstruct.py
[convert]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/convert/convert.py
[debug-repeat]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/debug/subtool/repeat.py
[iterative-debug]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/debug/subtool/iterative_debug_args.py
[debug-reduce]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/debug/subtool/reduce.py
[trt-loader]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/loader.py
[trt-profile]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/profile.py
[trt-config]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/config.py
[trt-runner]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/runner.py
[algorithm]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/algorithm_selector.py
[inspect-tactics]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/inspect/subtool/tactics.py
[diff-tactics]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/inspect/subtool/diff_tactics.py
[debug-build]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/debug/subtool/build.py
[debug-precision]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/debug/subtool/precision.py
[calibrator]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/calibrator.py
[run-script]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/run/run.py
[templates]: https://github.com/NVIDIA/TensorRT/tree/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/template/subtool
[hints]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/template/subtool/shard_hint.py
[patterns]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/multi_device/multi_device.py
[shard]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/multi_device/subtool/shard.py
[plugin-base]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/plugin/subtool/plugin_base.py
[plugin-replace]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/plugin/subtool/replace.py
[plugin-tune]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/plugin/subtool/autotune.py
[plugin-search]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/plugin/subtool/autotuner/optimization_strategy.py
[pyt-runner]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/pyt/runner.py
[tf-runner]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/tf/runner.py
[tf-loader]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/tf/loader.py
[tf-util]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/tf/util.py
[lpips]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L1596-L1867
[rtx-config]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/tensorrt_rtx/config.py
[onnx-dds]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/onnx/util.py
[cuda]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/cuda/cuda.py
[trt-reader]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/file_reader.py
[trt-view]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/loader.py#L1113-L1237
[trt-params]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/util.py#L242-L270
[output-match]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L563-L577
[output-shape]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/util/util.py#L821-L920
[trt-select]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/loader.py#L474-L520
[trt-mark]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/util.py#L323-L473
[trt-allocation]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/runner.py#L473-L505
[trt-budget]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/runner.py#L722-L760
[trt-preview]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/config.py#L231-L238
[trt-memory-options]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/args/backend/trt/runner.py#L46-L94
[trt-io]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/loader.py#L593-L679
[trt-vector]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/util.py#L879-L953
[trt-vector-run]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/runner.py#L380-L407
[trt-mark-debug]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/loader.py#L1241-L1274
[trt-decompose]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/loader.py#L561-L589
[trt-debug-listener]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/runner.py#L35-L76
[trt-stats]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/trt/util.py#L729-L767
[trt-stats-match]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/inspect/subtool/model/extractors/_trt.py#L237-L270
[trt-stats-option]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/inspect/subtool/model/model.py#L98-L106
[trt-graph]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/inspect/subtool/model/extractors/_trt.py#L57-L345
[viewer-data]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/inspect/subtool/model/graph_data.py#L22-L108
[run-split]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/struct.py#L313-L380
[iter-writer]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/json/serde.py#L382-L425
[inspect-data]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/inspect/subtool/data.py#L31-L201
[streaming-loader]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/data_loader.py#L384-L417
[multi-compare]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/comparator.py#L555-L831
[multi-groups]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/args/comparator/comparator.py#L200-L218
[comparison-cli]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/args/comparator/compare.py
[multi-bounds]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/args/comparator/compare.py#L266-L455
[postprocess-args]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/args/comparator/postprocess.py#L26-L133
[output-args]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/args/comparator/comparator.py#L274-L284
[invoke-script]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/common/loader.py#L75-L119
[saved-groups]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/args/comparator/comparator.py#L472-L550
[saved-aligned]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/comparator.py#L551-L831
[plugin-runner]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/pluginref/runner.py
[plugin-refs]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/backend/pluginref/references.py

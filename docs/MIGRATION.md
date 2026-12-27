# Polygraphy migration

[English](#english) · [简体中文](#简体中文)

## English

For a specific workflow, start with [command tests, missing option spellings and library boundaries](POLYGRAPHY_COVERAGE.md#english). The table below gives the history of each feature.

The target is the [Polygraphy 0.53.6 source tree](https://github.com/NVIDIA/TensorRT/tree/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy). The [porting guide](PORTING.md) maps implemented behavior to specific upstream files. Each stage keeps the MoonBit comparison library usable without a model runtime. The original [review proposal](../项目简介.md) covers the narrower first milestone.

| Stage | Scope | Verification |
| --- | --- | --- |
| v0.1, comparison | Ordered named tensors, JSON, strict shape checks, validation, five error modes, four scalar metrics, Top-K, index comparisons, aligned iterations and average verdicts | [Examples](../examples), [CLI and Polygraphy tests](../tests), [timing and memory](../benchmarks/README.md) |
| v0.2, interchange | [Numeric NPY and NPZ](PORTING.md#numpy-arrays) plus [Polygraphy JSON and data commands](PORTING.md#data-commands) implemented. Streamed iteration directories and [saved accuracy checks](WORKFLOWS.md#change-thresholds-without-loading-tensors) implemented. [Input metadata and replay](WORKFLOWS.md#generate-and-reuse-inputs) implemented | Round trips with NumPy and Polygraphy, malformed files, cross-target tests and large inputs |
| v0.3, runners | [Lazy sessions, buffered and streamed runs, ONNX Runtime](BACKENDS.md#english), symbolic inspection, packed tensors, CPU and GPU provider selection | [CPU oracle checks](../tests/backends/test_onnxrt.py), [opt-in hardware tests](../tests/backends/accelerator.py) and [runner timing](../benchmarks/runner.py) |
| v0.4, graph tools | [ONNX inspection, interactive HTML, lint, layer outputs, extraction, insertion, cleanup and constant folding](GRAPH.md#english). Structured sparsity, proxy weights, external data and FP16 conversion implemented. | Check transformed graphs, compare outputs where semantics should be preserved and reproduce known failures |
| v0.5, debugging | [Repeat, classify, archive, replay and reduce](DEBUG.md#english). Direct commands or interactive checks. | [Cross-tool replay](../tests/test_debug.py), [numeric reduction and revalidation](../tests/backends/test_reduce.py) |
| v0.6, TensorRT | [Engine building, plan inspection and execution, parser support, profiles, timing caches, plugins and tactic replay](TENSORRT.md#english). Optional Linux C++ module, direct CUDA transfers and packed sessions. | [GPU verification](../tests/accelerators), [offline tactics](../tests/test_tactics.py), [direct benchmarks](../benchmarks/README.md#direct-tensorrt-inference) |
| v0.7, calibration and debugging | [INT8 calibration and cache exchange](CALIBRATION.md#english), [build and precision debugging](ENGINE_DEBUG.md#english) | Compare four algorithm caches with Polygraphy, inspect actual INT8 formats and repeat final precision checks on the GPU |
| v0.8, templates and sharding | [Editable graph and builder scripts](TEMPLATES.md#english), [context and tensor parallel graphs](SHARD.md#english) | SDK and Polygraphy loader tests, bidirectional hints, bit-preserving weights and simulated CPU collectives |
| v0.9, plugin workflows | [CPU references](PLUGINREF.md#english), [subgraph rules, Python hooks, replacement and autotuning](PLUGINS.md#english) | Cross-tool YAML, CPU and GPU trials, negative cases, [normalization benchmark](../benchmarks/README.md) |
| v0.10, framework runners | [PyTorch and TensorFlow](FRAMEWORKS.md#english) with persistent Python workers, named bindings, timelines and packed tensors | [Framework tests](../tests/frameworks) with real TensorFlow sessions, PyTorch CPU and CUDA, three-way ONNX comparisons and [timings](../benchmarks/README.md#framework-runners) |
| v0.11, perceptual scores | [LPIPS image comparison](PERCEPTUAL.md#english), optional reusable ONNX model, per-output bounds and saved verdicts | [LPIPS parity](../tests/perceptual) against the AlexNet 0.1 comparator, image batches, averages and model-free rechecks |
| v0.12, TensorRT-RTX | [Offline builds, device-specific targets, engine inspection, cached and streaming inference](RTX.md#english) | [CPU builds and optional device checks](../tests/rtx) with Polygraphy plans in both directions, profile ranges, error paths and JIT cache replay |
| v0.13, TensorRT Python plugins | [Trusted registration for parsing, building, plan inspection, inference and plugin tuning](PYTHON_PLUGINS.md#english) | [GPU tests](../tests/accelerators/test_python_plugins.py) for device copies, plan exchange, graph replacements and worker cleanup |
| v0.14, data-dependent shapes | [List runtime controls and insert typed upper bounds](GRAPH.md#limit-data-dependent-sizes) | [Discovery and runtime tests](../tests/backends/test_bounds.py) using Polygraphy, the ONNX checker and ONNX Runtime |
| v0.15, TensorFlow conversion | [Export frozen graphs, checkpoints, Keras and SavedModel](FRAMEWORKS.md#convert-tensorflow-to-onnx) with optional tf2onnx and build engines | [Direct engine trials](../tests/accelerators/check_tensorflow.py). Compare default and unoptimized exports with [Polygraphy and TensorFlow outputs](../tests/frameworks/test_tf.py) |
| v0.16, CUDA | [Native device arrays, views, streams and bounded host staging](CUDA.md#english) | [Deferred CPU copies](../tests/native/cuda.c), [device checks](../tests/accelerators/test_cuda_device.py) and [timings](../benchmarks/README.md#cuda-copies) |
| v0.17, TensorRT engine loading | [Seekable file input and bounded device staging](TENSORRT.md#streaming-engine-files) | [CPU file tests](../tests/native/plan_file.cpp), [CUDA callbacks](../tests/accelerators/file_reader.cpp), SDK interoperability and [peak RSS](../benchmarks/README.md#engine-loading) |
| v0.18, network visualization | [Pre-optimization TensorRT views and offline replay](NETWORK.md#english) | [CPU snapshot checks](../tests/test_network_snapshot.py), [Polygraphy topology, types and parameters](../tests/accelerators/test_network.py) and exact plugin replay |
| v0.19, output alignment | [Explicit aliases, Polygraphy matching and optional layout adaptation](MATCHING.md#english). Bounded exact median and quantile selection | [Matching tests](../tests/test_matching.py), [rank selection](../comparator/order_wbtest.mbt), ONNX Runtime replay, LPIPS and [measurements](../benchmarks/README.md) |
| v0.20, intermediate outputs | [Select and exclude TensorRT outputs](NETWORK.md#select-intermediate-tensorrt-outputs) during parsing and engine construction | [Output selection](../tests/accelerators/test_outputs.py) against Polygraphy, ONNX Runtime and plugin builds, plus [CPU checks](../tests/native/trt_outputs.cpp) |
| v0.21, TensorRT memory | [Activation storage, V2 weight budgets and live memory counters](TRT_MEMORY.md#english) | [Packed sessions, Python plugins and Polygraphy](../tests/accelerators/test_memory.py), shape inputs and multiple profiles |
| v0.22, TensorRT I/O | [Per-port and global datatypes and formats](TRT_IO.md#english), live network preview and final engine layouts | [Polygraphy API and plan comparison](../tests/accelerators/test_io.py), [CPU validation](../tests/test_trt_io.py) |
| v0.23, TensorRT transport | [Convert channel layouts](TRT_IO.md#run-channel-layouts) with bounded staging across ports and batches | [CPU layout tests](../tests/native/trt_layout.cpp), [Polygraphy byte comparisons](../benchmarks/trt_layout.py), [mixed GPU layouts](../tests/accelerators/test_layouts.py) |
| v0.24, debug tensors | [Named and unfused captures](TRT_DIAGNOSTICS.md#english), per-inference limits and decomposable attention | [Engine exchange and callback tests](../tests/accelerators/test_diagnostics.py), [SDK attention test](../tests/accelerators/attention.cpp) and [CPU limits](../tests/native/trt_debug.cpp) |
| v0.25, layer statistics | [Combine recorded values with engine layers](TRT_TENSOR_INFO.md#english), with live and offline inspection | [Saved inspector tests](../tests/test_trt_tensor_info.py) and [Polygraphy engine checks](../tests/accelerators/test_tensor_info.py) |
| v0.26, TensorRT graph viewer | [Interactive network and engine graphs](TRT_VIEWER.md#english) with offline replay, profile ranges and measurements | [Browser and CLI tests](../tests/test_trt_viewer.py) and [Polygraphy graph data](../tests/accelerators/test_viewer.py) |
| v0.27, run files | [Seekable iteration reads and streamed summaries](INDEXED_RUNS.md#english) for single JSON files and directories | [Differential tests](../tests/test_indexed_runs.py), [model replay](../tests/backends/test_onnxrt.py) and [time and memory](../benchmarks/README.md#iteration-directories) |
| v0.28, data inspection | [Read input directories and saved accuracy reports](WORKFLOWS.md#inspect-inputs-and-saved-scores), including multiple criteria and original thresholds | [Polygraphy CLI, streaming inputs and per-output scores](../tests/test_inspect_data.py) |
| v0.29, saved inputs | [Index input lists and replay individual feeds](INDEXED_RUNS.md#replay-a-single-file-of-inputs) in native and Polygraphy JSON | [Cross-format checks](../tests/test_indexed_feeds.py), [ONNX Runtime](../tests/backends/test_onnxrt.py) and [input benchmarks](../benchmarks/README.md#input-lists) |
| v0.30, multiple criteria | [Compare and recheck several metrics together](MULTI_COMPARE.md#english), preserving iteration order, criteria and per-output thresholds | [Polygraphy parity](../tests/test_multiple.py), [forward-call counts](../tests/frameworks/test_pyt.py) and [replay benchmark](../benchmarks/README.md#multiple-criteria) |
| v0.31, postprocessing | [Apply Top-K rules once per output](MULTI_COMPARE.md#postprocess-runner-outputs) before validation or comparison, retaining raw model results | [Polygraphy pipeline](../tests/test_postprocess.py), [stream callbacks](../runs_test.mbt) and [live replay](../tests/backends/test_onnxrt.py) |
| v0.32, saved runners | [Compare independent result files](WORKFLOWS.md#compare-separate-result-files) with or without a live model, aligning samples across uneven batch boundaries | [Upstream CLI and data checks](../tests/test_saved_runners.py), [ONNX Runtime](../tests/backends/test_onnxrt.py) and [resource use](../benchmarks/README.md#multiple-criteria) |
| v0.33, joint checks | [Validate values and compare accuracy](MULTI_COMPARE.md#check-finite-values-and-accuracy-together) on the same samples | [Polygraphy exit codes](../tests/test_evaluation.py), [stream callbacks](../evaluation_test.mbt) and [CPU inference](../tests/backends/test_onnxrt.py) |
| v0.34, input capture | [Export raw input tensors](BACKENDS.md#capture-input-bytes) and replay multiple input files and directories in order | [Byte parity with NumPy and Polygraphy](../tests/backends/test_capture.py) for cached and streamed inference |
| v0.35, run scripts | [Generate a reviewable Python replay script](TEMPLATES.md#replay-a-run-command) before loading a model | [Upstream script verdicts and literal arguments](../tests/test_run_script.py) and [live CPU replay](../tests/backends/test_capture.py) |
| v0.36, validation performance | [Recognize finite values before classifying exceptions](../comparator/validate.mbt) | [Rotated in-memory trials and joint replay](../benchmarks/README.md#validation-with-four-criteria), [IEEE 754 edge cases](../ecosystem_test.mbt) |
| v0.37, runner isolation | [Use a fresh process per runner](BACKENDS.md#isolate-model-processes), share the first runner's inputs and set an optional deadline | [Polygraphy comparison, timeouts and cleanup](../tests/backends/test_isolated.py) |
| v0.38, input generation | [Match NumPy and PyTorch CPU sequences](WORKFLOWS.md#generate-and-reuse-inputs) with named value ranges | [Polygraphy CLI](../tests/backends/test_capture.py), [PyTorch CPU](../tests/frameworks/test_sampler.py) and [MoonBit tests](../loader_test.mbt) |
| v0.39, Python inputs | [Load trusted scripts](INPUT_SCRIPTS.md#english) for generation, inference, lint and INT8 calibration | [Independent MoonBit client](../tests/test_script_api.py), [ONNX Runtime and Polygraphy](../tests/backends/test_loader_script.py) and [TensorRT](../tests/accelerators/test_calibration.py) |
| v0.40, output-specific checks | [Read Polygraphy comparison options](../README.md#per-output-tolerances) with defaults and named overrides | [CLI parity and saved scores](../tests/test_tolerances.py), [live models](../tests/backends/test_onnxrt.py) and [LPIPS](../tests/perceptual/test_lpips.py) |
| v0.41, visual diagnostics | [Render offline SVG heatmaps and error scatter plots](ERROR_PLOTS.md#english) from the aligned outputs | [Polygraphy numeric inputs and pooling](../tests/test_plots.py), [live and isolated inference](../tests/backends/test_capture.py), [MoonBit error views](../comparator/error_view_test.mbt) |
| v0.42, tensor interchange | [Read and write ONNX TensorProto files](TENSORPROTO.md#english) using portable packed APIs or the native CLI | [Check both storage formats against ONNX](../tests/backends/test_tensorproto.py), [wire and precision cases](../backend/onnx/tensor_proto_test.mbt) |
| v0.43, ONNX test sets | [Import and replay model test directories](TENSORPROTO.md#import-a-model-test-directory) with optional port checks and Polygraphy output | [Real ONNX fixtures](../tests/backends/test_onnx_cases.py), [MNIST round trip](TENSORPROTO.md#verify-the-mnist-run) |
| v0.44, ONNX test export | [Restore ONNX test directories](TENSORPROTO.md#export-an-onnx-test-directory) from saved feeds and results | [Stream alignment and round trips](../tests/backends/test_onnx_export.py), [unmodified ONNX Runtime test tool](../examples/integrations/onnxruntime-mnist/verify_roundtrip.py) |
| v0.45, Ascend | [ATC conversion, AscendCL sessions and discrete batches](ASCEND.md#english) | [910B4 example](../examples/ascend/smoke.sh), [MNIST replay](../examples/ascend/verify_mnist.py) and [CPU regression tests](../tests/test_ascend.py) |
| v0.46, Ascend targets | [Physical board health and offline OM inspection](ASCEND.md#check-an-a3-or-950-target) | [Target mismatch tests](../tests/test_ascend_board.py), 12 offline ATC builds for A3, 950PR and 950DT, [950PR device results](ASCEND.md#replay-mnist-without-an-npu) and [two A3 9382 chips](ASCEND.md#compare-two-a3-chips) |
| v0.46, downstream libraries | [Python outputs and a native MoonBit consumer](../examples/integrations/README.md#english) | [Four CPU comparisons and regression controls](../examples/integrations/python/run.py) and [Luna Flow matrix tests](../examples/integrations/luna-flow/matrix_wbtest.mbt) |
| v0.47, output scripts | [Trusted per-iteration transforms and comparison rules](OUTPUT_SCRIPTS.md#english) for live and saved runs | [Same-script Polygraphy checks and Ascend replay](../tests/test_output_scripts.py), [real ONNX Runtime sessions](../tests/backends/test_output_callbacks.py) and [MoonBit consumer](../tests/test_script_api.py) |
| v0.48, ONNX Runtime sessions | [Provider priority, optimization levels and CANN](BACKENDS.md#provider-priority) | [Polygraphy and CPU/Azure](../tests/backends/test_ort_priority.py), [native registration](../tests/native/ort_providers.c) and [CANN wheel on CPU](../tests/backends/cann_wheel.py) |
| v0.49, external weights | [Numbered ONNX files and graph editing with missing weights](GRAPH.md#save-one-file-per-weight) | [Polygraphy exchange and ONNX Runtime](../tests/backends/test_external_layout.py), [multi-rank rollback](../tests/backends/test_shard.py) |
| v0.50, constant folding | [Isolate failed branches and recover constant inputs](GRAPH.md#isolate-constant-evaluation-failures) | [Polygraphy and ONNX Runtime](../tests/backends/test_fold_partitions.py), [portable tests](../backend/onnx/fold_wbtest.mbt) and [end-to-end timing](../benchmarks/fold_partitions.py) |
| v0.51, sample shapes | [Infer exact shapes from one feed](GRAPH.md#infer-shapes-from-one-sample) in sanitize and extract | [Polygraphy and CPU checks](../tests/backends/test_fallback_shapes.py) and [an exported Iris pipeline](../examples/integrations/python/specialize_iris.py) |
| v0.52, static shapes | [Infer symbolic shapes with Python ONNX](GRAPH.md#infer-shapes-with-onnx) during editing, conversion and reduction | [Missing native runtime](../tests/backends/test_static_shapes.py), [numeric reduction](../tests/backends/test_reduce.py) and [CLI benchmarks](../benchmarks/shape_inference.py) |
| v0.53, script scores | [Save, average and recheck named script results](OUTPUT_SCRIPTS.md#save-and-recheck-scores) | [Six Polygraphy result classes and negative cases](../tests/test_script_scores.py), [A3 recording benchmark](../benchmarks/output_scripts.py) |
| v0.54, script thresholds | [Recheck scores with the same Python rule](OUTPUT_SCRIPTS.md#reuse-a-threshold-rule) | [Cross-CLI thresholds, aggregation and invalid policies](../tests/test_script_thresholds.py) |
| v0.55, TensorRT builder controls | [Streams, tactic sources, tiling, hardware compatibility and cache policy](TENSORRT.md#builder-controls) | [Polygraphy template parity](../tests/test_trt_controls.py), [SDK dispatch without a GPU](../tests/accelerators/controls.cpp) and [opt-in plan comparison](../tests/accelerators/test_tensorrt.py) |
| v0.56, TensorRT ONNX parsing | [Parser masks and plugin InstanceNormalization](TENSORRT.md#onnx-parser-flags) | [Option precedence against Polygraphy](../tests/test_trt_parser.py) and [opt-in native and plugin plans against CPU](../tests/accelerators/test_network.py) |
| v0.57, Mooncakes | [Library and native CLI installation](REVIEW.md#verify-the-package) | [Archive and downstream checks](../tests/verify_package.py), [executable quick start](../README.mbt.md) |
| v0.58, per-runner device selection | [Compare logical devices with fixed feeds and replay offline](DEVICES.md#english) | [CPU and Polygraphy parity](../tests/backends/test_devices.py), [simulated NPU contexts](../tests/test_ascend.py) and [missing CANN SDK](../tests/backends/cann_wheel.py) |
| v0.59, command inventory | [Option aliases and TensorRT model display](TENSORRT.md#polygraphy-aliases) and the [upstream inventory](POLYGRAPHY_COVERAGE.md#english) | [Templates and offline dispatch](../tests/test_trt_aliases.py), [command paths and source counts](../tests/test_inventory.py) |
| Accelerator tools | Multi-GPU verification still requires a compatible host | Gate integration tests on available dependencies and hardware. Report unavailable tests separately |

Backend-specific dependencies belong in optional packages. MoonBit packages, errors, async I/O and the CLI supply language-specific equivalents for common types, exceptions, logging and argument handling. A mapped feature needs a working entry point, examples and reproducible checks. Support for a subset of a backend does not imply support for all its devices or operators.

## 简体中文

查找具体用法时，可先看[各命令的测试、待核对参数和库的支持范围](POLYGRAPHY_COVERAGE.md#简体中文)。下表按开发阶段记录功能变化。

迁移目标是固定版本的 Polygraphy 0.53.6。[源码映射](PORTING.md)记录实现位置、数值语义和差异。[申报书](../项目简介.md)只描述首版目标。各阶段都保持核心比较库可独立使用。

| 阶段 | 范围 | 验证 |
| --- | --- | --- |
| v0.1 比较 | JSON、严格名称与形状检查、五种误差模式、四项指标、Top-K、索引比较和多轮汇总 | 用手算样例、Polygraphy 对照和性能基准验证。 |
| v0.2 数据交换 | 已支持 NPY、NPZ、类型校验、Polygraphy 保存结果、检查、拼接、合并、按轮读写和[保存报告后重新设阈值](WORKFLOWS.md#不读原始张量重新设阈值)。支持张量元数据、可复现的输入生成和缓存复用 | 验证跨工具往返、错误输入和大文件。 |
| v0.3 推理运行器 | [按需加载、缓存和流式推理、ONNX Runtime](BACKENDS.md#简体中文)、动态形状、原始字节和 CPU/GPU 选择 | 对照 Polygraphy 逐轮比较，并单独验证硬件。 |
| v0.4 计算图工具 | [ONNX 读取、检查、离线交互页面、中间输出、提取、插入、清理和常量折叠](GRAPH.md#简体中文)。已支持稀疏检查、剪枝、剥离、替代权重、外部数据和 FP16 转换 | 对保留语义的变换同时验证图结构和执行结果。 |
| v0.5 故障定位 | [重复执行、分类、归档、回放和故障缩减](DEBUG.md#简体中文)。支持自定义命令和交互判定 | 使用 Polygraphy 双向回放并对照实际数值异常，最终候选重新执行。 |
| v0.6 TensorRT | [引擎构建、检查与推理、解析器支持范围、动态形状、计时缓存、插件加载和策略回放](TENSORRT.md#简体中文)。可选 Linux 模块使用 CUDA 传输 | 验证与 Polygraphy 双向交换、逐轮结果和端到端耗时。 |
| v0.7 校准与调试 | [INT8 校准及缓存交换](CALIBRATION.md#简体中文)、[重复构建与精度搜索](ENGINE_DEBUG.md#简体中文) | 用 Polygraphy 对照四种算法的缓存，检查实际 INT8 精度并在 GPU 上重新构建与复验。 |
| v0.8 模板和切分 | [改图与构建脚本](TEMPLATES.md#简体中文)、[上下文并行和张量并行](SHARD.md#简体中文) | 验证脚本兼容性、分片配置互读、低位权重和 CPU 模拟通信后的结果。 |
| v0.9 插件 | [CPU 参考实现](PLUGINREF.md#简体中文)、[子图规则、脚本、替换与调优](PLUGINS.md#简体中文) | 验证 YAML 互读、CPU 和 GPU 搜索、异常路径与归一化性能。 |
| v0.10 框架运行器 | [PyTorch 与 TensorFlow](FRAMEWORKS.md#简体中文) 支持常驻解释器、端口映射、时间线与原始字节输入 | 用 TensorFlow CPU 会话、PyTorch CPU 和 CUDA、ONNX Runtime 做逐元素对照并记录性能。 |
| v0.11 感知指标 | [LPIPS 图像比较](PERCEPTUAL.md#简体中文)支持复用本地模型、按输出设置上限、批量和多轮均值 | 用 Polygraphy 逐项对照，并双向复查保存的报告。 |
| v0.12 TensorRT-RTX | [离线构建、目标架构、引擎检查、缓存与流式运行](RTX.md#简体中文) | 通过 Polygraphy 双向加载引擎，核对多组形状、设备推理和运行时缓存。 |
| v0.13 TensorRT Python 插件 | [可信脚本注册、引擎构建与检查、推理和替换调优](PYTHON_PLUGINS.md#简体中文) | [GPU 测试](../tests/accelerators/test_python_plugins.py)覆盖设备复制、双向交换、图替换和工作进程退出。 |
| v0.14 数据依赖形状 | [列出未设上限的尺寸控制张量并插入上限](GRAPH.md#限制依赖输入数据的尺寸) | 与 Polygraphy 对照，使用 ONNX 检查器和 ONNX Runtime 验证结构、类型和执行结果。 |
| v0.15 TensorFlow 转换 | [导出冻结图、检查点、Keras 和 SavedModel](FRAMEWORKS.md#将-tensorflow-转为-onnx)。沿用端口别名 | 用 Polygraphy、TensorFlow 和 ONNX Runtime 逐轮验证。[核对两种引擎](../tests/accelerators/check_tensorflow.py)。 |
| v0.16 CUDA | [原生设备数组、视图、流和有上限的锁页缓冲](CUDA.md#简体中文) | 模拟延迟拷贝和故障，在实机上与 Polygraphy 逐字节对照并[实测耗时](../benchmarks/README.md#cuda-传输)。 |
| v0.17 引擎加载 | [按需读取 TensorRT 文件并限制中转内存](TENSORRT.md#流式加载引擎文件) | 验证大文件定位、截断、主机与显存写入、引擎互读和[进程峰值](../benchmarks/README.md#引擎加载)。 |
| v0.18 网络可视化 | [优化前的 TensorRT 网络与离线回放](NETWORK.md#简体中文) | 验证 CPU 离线快照，与 Polygraphy 对照连接、类型和参数，逐字节复核插件网络 |
| v0.19 输出对齐 | [名称映射、Polygraphy 自动匹配和可选的形状对齐](MATCHING.md#简体中文)，限制中位数和分位数所需的临时内存 | 对照 Polygraphy 和排序结果，验证 ONNX Runtime 回放、LPIPS 和[性能记录](../benchmarks/README.md) |
| v0.20 中间输出 | [按名称、通配符或层类型选择 TensorRT 输出](NETWORK.md#选择-tensorrt-中间输出)，支持排除和插件构建 | 与 Polygraphy 和 ONNX Runtime 对照输出顺序及三轮数值，检查错误请求不会生成引擎或缓存 |
| v0.21 推理内存 | [TensorRT 激活值分配、常驻权重预算及实时内存统计](TRT_MEMORY.md#简体中文) | 验证不同批次、优化配置和形状输入，对照 Polygraphy、ONNX Runtime 及插件进程 |
| v0.22 引擎输入输出 | [按端口或全局指定类型和布局](TRT_IO.md#简体中文)，检查解析后的配置及引擎实际布局 | 对照 Polygraphy API、引擎推理和插件，并在 CPU 上验证无效参数 |
| v0.23 通道布局 | [按引擎的实际布局传输](TRT_IO.md#执行通道布局转换)，复用有上限的锁页缓冲区 | 验证通道填充、不同批大小、Polygraphy 字节顺序和 ONNX Runtime 输出 |
| v0.24 调试张量 | [按名称或未融合张量采集](TRT_DIAGNOSTICS.md#简体中文)，限制单轮字节数并允许注意力内核回退 | 验证双向引擎交换、逐轮清理、插件、混合推理及注意力层配置 |
| v0.25 层统计 | [将实测张量与引擎层对应](TRT_TENSOR_INFO.md#简体中文)，可在 CPU 上复查保存的结果 | [离线测试](../tests/test_trt_tensor_info.py)和[同一引擎的 Polygraphy 对照](../tests/accelerators/test_tensor_info.py) |
| v0.26 TensorRT 图查看器 | [交互查看网络与引擎](TRT_VIEWER.md#简体中文)，支持离线回放、优化配置与实测统计 | [浏览器与命令行测试](../tests/test_trt_viewer.py)，[对照 Polygraphy 图数据](../tests/accelerators/test_viewer.py) |
| v0.27 分轮读取 | [按位置读取单个 JSON 中的多轮结果](INDEXED_RUNS.md#简体中文)，汇总文件及目录的统计 | [两种格式和目录对照](../tests/test_indexed_runs.py)、[模型回放](../tests/backends/test_onnxrt.py)与[时间和峰值内存](../benchmarks/README.md#iteration-directories) |
| v0.28，数据查看 | [查看输入目录和精度报告](WORKFLOWS.md#查看输入和已保存的精度报告)，保留多种比较方法和原有阈值 | [对照 Polygraphy 命令行、逐轮输入和各输出的分数](../tests/test_inspect_data.py) |
| v0.29，输入文件 | [为输入列表建立索引并按轮回放](INDEXED_RUNS.md#回放单个输入文件)，兼容原生与 Polygraphy JSON | [跨格式验证](../tests/test_indexed_feeds.py)、[ONNX Runtime](../tests/backends/test_onnxrt.py) 和[输入基准](../benchmarks/README.md#input-lists) |
| v0.30，多指标比较 | [同时比较和复查多项指标](MULTI_COMPARE.md#简体中文)，保留轮次、指标顺序和各输出的阈值 | [Polygraphy 对照](../tests/test_multiple.py)、[模型调用计数](../tests/frameworks/test_pyt.py)和[回放基准](../benchmarks/README.md#multiple-criteria) |
| v0.31，后处理 | [按输出设置 Top-K 和轴](MULTI_COMPARE.md#运行器输出后处理)，校验或比较前只处理一次，保留推理原始值 | [Polygraphy 对照](../tests/test_postprocess.py)、[流式回调](../runs_test.mbt)和[推理回放](../tests/backends/test_onnxrt.py) |
| v0.32，已保存的运行器 | [对齐独立结果文件](WORKFLOWS.md#对齐独立结果文件)，支持不同分批方式和可选的实时模型 | [上游 CLI 与数据检查](../tests/test_saved_runners.py)、[ONNX Runtime](../tests/backends/test_onnxrt.py)和[资源用量](../benchmarks/README.md#multiple-criteria) |
| v0.33，联合检查 | [同时检查有限值和精度](MULTI_COMPARE.md#同时检查有限值和精度)，共享同一轮输出 | [Polygraphy 退出码](../tests/test_evaluation.py)、[流式回调](../evaluation_test.mbt)和 [CPU 推理](../tests/backends/test_onnxrt.py) |
| v0.34，推理输入 | [导出原始输入字节](BACKENDS.md#导出原始输入字节)，按顺序回放多个文件和目录 | [与 NumPy 和 Polygraphy 逐字节对照](../tests/backends/test_capture.py)，覆盖缓存和流式推理 |
| v0.35，运行脚本 | [在加载模型之前生成可编辑的 Python 脚本](TEMPLATES.md#回放运行命令) | [上游脚本判定与参数保真](../tests/test_run_script.py)、[CPU 回放](../tests/backends/test_capture.py) |
| v0.36，校验性能 | [先筛出有限数值再区分异常类型](../comparator/validate.mbt) | [内存与回放基准](../benchmarks/README.md#联合校验与比较)、[IEEE 754 边界测试](../ecosystem_test.mbt) |
| v0.37，进程隔离 | [每个运行器使用独立进程](BACKENDS.md#隔离模型进程)，共享首个运行器的输入并可按进程限时 | [Polygraphy 对照、超时和清理测试](../tests/backends/test_isolated.py) |
| v0.38，输入生成 | [按输入名设置范围，复现 NumPy 和 PyTorch CPU 的采样序列](WORKFLOWS.md#生成并复用输入) | [Polygraphy CLI](../tests/backends/test_capture.py)、[PyTorch CPU](../tests/frameworks/test_sampler.py) 和 [MoonBit 测试](../loader_test.mbt) |
| v0.39，脚本输入 | [用可信 Python 脚本](INPUT_SCRIPTS.md#简体中文)生成输入、推理、检查模型和校准 INT8 | [独立 MoonBit 工程](../tests/test_script_api.py)、[ONNX Runtime 和 Polygraphy](../tests/backends/test_loader_script.py)、[TensorRT](../tests/accelerators/test_calibration.py) |
| v0.40，分输出判定 | [读取 Polygraphy 的比较参数](../README.md#按张量设置容差)，支持默认值和按名称覆盖 | [命令行对照与保存结果](../tests/test_tolerances.py)、[模型推理](../tests/backends/test_onnxrt.py) 和 [LPIPS](../tests/perceptual/test_lpips.py) |
| v0.41，误差可视化 | [将对齐后的输出绘制为离线 SVG 热力图和散点图](ERROR_PLOTS.md#简体中文) | [Polygraphy 数值对照和分块检查](../tests/test_plots.py)、[推理与进程隔离](../tests/backends/test_capture.py)、[MoonBit 误差读取](../comparator/error_view_test.mbt) |
| v0.42，张量交换 | [通过打包接口或命令行读写 ONNX TensorProto 文件](TENSORPROTO.md#简体中文) | [与 ONNX 对照两种存储方式](../tests/backends/test_tensorproto.py)、[编码和精度边界](../backend/onnx/tensor_proto_test.mbt) |
| v0.43，ONNX 测试集 | [导入并回放模型测试目录](TENSORPROTO.md#导入模型测试目录)，可选端口校验和 Polygraphy 输出 | [ONNX 自带用例](../tests/backends/test_onnx_cases.py)、[复核 MNIST 接入结果](TENSORPROTO.md#复核-mnist-接入结果) |
| v0.44，测试集导出 | [用已保存的输入和结果还原 ONNX 测试目录](TENSORPROTO.md#导出-onnx-测试目录) | [跨文件对齐与往返验证](../tests/backends/test_onnx_export.py)、[原版 ONNX Runtime 测试工具](../examples/integrations/onnxruntime-mnist/verify_roundtrip.py) |
| v0.45，昇腾 | [ATC 转换、AscendCL 会话与动态批量档位](ASCEND.md#简体中文) | [910B4 示例](../examples/ascend/smoke.sh)、[MNIST 回放](../examples/ascend/verify_mnist.py)和 [CPU 回归测试](../tests/test_ascend.py) |
| v0.46，昇腾目标型号 | [板卡健康检查与 OM 离线核验](ASCEND.md#核对-a3-和-950-的目标型号) | [目标错配测试](../tests/test_ascend_board.py)、三种型号的 12 份 ATC 离线编译结果、[950PR 真机结果](ASCEND.md#在没有-npu-的机器上回放-mnist)及 [A3 9382 双芯片核验](ASCEND.md#核对-a3-两颗芯片的输出) |
| v0.46，下游库接入 | [Python 输出与独立 MoonBit 工程](../examples/integrations/README.md#简体中文) | [四组 CPU 比对与错误对照](../examples/integrations/python/run.py)及 [Luna Flow 矩阵测试](../examples/integrations/luna-flow/matrix_wbtest.mbt) |
| v0.47，输出脚本 | 为实时推理和结果回放提供[逐轮后处理与比较脚本](OUTPUT_SCRIPTS.md#简体中文) | [Polygraphy 同脚本对照和昇腾回放](../tests/test_output_scripts.py)、[真实 ONNX Runtime 会话](../tests/backends/test_output_callbacks.py)及[独立 MoonBit 工程](../tests/test_script_api.py) |
| v0.48，ONNX Runtime 会话 | [执行提供程序优先级、图优化和 CANN](BACKENDS.md#执行提供程序优先级) | [Polygraphy 与 CPU/Azure 对照](../tests/backends/test_ort_priority.py)、[原生注册测试](../tests/native/ort_providers.c)和 [CANN 安装包的 CPU 验证](../tests/backends/cann_wheel.py) |
| v0.49，外部权重 | [逐权重保存和缺失权重时的图编辑](GRAPH.md#每个权重单独保存) | [Polygraphy 互读和 ONNX Runtime 对照](../tests/backends/test_external_layout.py)、[跨分片回滚](../tests/backends/test_shard.py) |
| v0.50，常量折叠 | [隔离失败分支并继续折叠其常量输入](GRAPH.md#隔离常量求值失败) | [Polygraphy 和 ONNX Runtime 对照](../tests/backends/test_fold_partitions.py)、[跨平台测试](../backend/onnx/fold_wbtest.mbt)和[端到端计时](../benchmarks/fold_partitions.py) |
| v0.51，样本形状推断 | 在清理模型或裁剪子图时[用一组样本推断形状](GRAPH.md#用一组样本推断形状) | [Polygraphy 和 CPU 对照](../tests/backends/test_fallback_shapes.py)、[导出的 Iris 流水线](../examples/integrations/python/specialize_iris.py) |
| v0.52，静态形状推断 | 编辑、转换或缩减模型时[通过 ONNX 推断符号维度](GRAPH.md#用-onnx-静态推断形状) | [缺少原生运行库的环境](../tests/backends/test_static_shapes.py)、[数值故障缩减](../tests/backends/test_reduce.py)和[命令行基准](../benchmarks/shape_inference.py) |
| v0.53，脚本评分 | [保存、平均和复查脚本返回的具名评分](OUTPUT_SCRIPTS.md#保存评分并复查) | [六类 Polygraphy 结果与异常输入](../tests/test_script_scores.py)、[A3 记录回放基准](../benchmarks/output_scripts.py) |
| v0.54，脚本阈值 | [用同一段 Python 规则复查评分](OUTPUT_SCRIPTS.md#复用阈值规则) | [双 CLI 对照阈值、聚合方式和异常规则](../tests/test_script_thresholds.py) |
| v0.55，TensorRT 构建参数 | [流、算法来源、分块、硬件兼容性和缓存策略](TENSORRT.md#构建参数) | [Polygraphy 模板对照](../tests/test_trt_controls.py)、[无 GPU 的 SDK 调用验证](../tests/accelerators/controls.cpp)和[可选的引擎实测](../tests/accelerators/test_tensorrt.py) |
| v0.56，TensorRT 解析 ONNX | [标记组合与插件版 InstanceNormalization](TENSORRT.md#onnx-解析参数) | [与 Polygraphy 核对参数优先级](../tests/test_trt_parser.py)，可选[原生引擎和插件引擎与 CPU 对照](../tests/accelerators/test_network.py) |
| v0.57，Mooncakes | [独立安装库与原生 CLI](REVIEW.md#验证安装包) | [打包和下游验证](../tests/verify_package.py)、[可运行的最小样例](../README.mbt.md) |
| v0.58，按运行器选择设备 | [用固定输入核对逻辑设备并离线复查](DEVICES.md#简体中文) | [CPU 与 Polygraphy 对照](../tests/backends/test_devices.py)、[模拟 NPU 上下文](../tests/test_ascend.py)和[缺少 CANN SDK](../tests/backends/cann_wheel.py) |
| v0.59，命令核对 | [参数别名和 TensorRT 模型查看](TENSORRT.md#polygraphy-参数别名)及[上游清单](POLYGRAPHY_COVERAGE.md#简体中文) | [模板和离线分发](../tests/test_trt_aliases.py)、[命令路径和源码统计](../tests/test_inventory.py) |
| 加速器 | 实际多卡验证仍需具备多块兼容 GPU 的主机 | 依赖设备的项目单独记录实测与未测范围。 |

后端依赖独立安装。公共类型、异常、日志和参数解析采用 MoonBit 对应机制。每项功能都会给出入口、示例与验证方法，并标明支持的设备、格式和算子范围。

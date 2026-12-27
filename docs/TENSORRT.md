# Direct TensorRT execution

[English](#english) · [简体中文](#简体中文)

## English

See [INT8 calibration](CALIBRATION.md#english) and [build and precision debugging](ENGINE_DEBUG.md#english). [Capture debug tensors](TRT_DIAGNOSTICS.md#english) to trace a marked engine and [match recorded values to layers](TRT_TENSOR_INFO.md#english). [Open a standalone graph](TRT_VIEWER.md#english) to follow the measurements through the engine. Recompile the optional module for ABI 4 after upgrading from 0.6.

Use `--trt` to build and run serialized TensorRT engines. The [MoonBit backend](../backend/trt) loads its C++ module on demand. `--provider tensorrt` still selects the [ONNX Runtime execution provider](BACKENDS.md#english). Offline comparison, ONNX graph editing and tactic file inspection work without the SDK.

### Build the optional module

The tested combination is Linux x86-64, TensorRT 10.16.1, CUDA 13, a compatible NVIDIA driver, CMake, C++17 and nlohmann-json. Install matching SDK headers and libraries separately. Set `MTC_TRT_INCLUDE` to the directory containing `NvInfer.h` and `MTC_TRT_LIB` to the directory with the TensorRT, ONNX parser and plugin libraries if CMake cannot locate them. Make matching CUDA, TensorRT and cuDNN libraries visible to the dynamic loader. Use a trusted absolute path for `MTC_TRT_BRIDGE`.

```sh
cmake -S backend/trt/native -B target/trt -DCMAKE_BUILD_TYPE=Release
cmake --build target/trt --parallel 1
export MTC_TRT_BRIDGE="$PWD/target/trt/libmtc_trt.so"
moon build --release --deny-warn
moon run cmd/moontensorcheck -- inspect runtime --trt --json
```

Register [TensorRT Python plugins](PYTHON_PLUGINS.md#english) in a dedicated worker with `--python-plugins FILE.py... --allow-python`. Only load trusted engines, modules and plugins. A plan can contain executable code. Embedded host code requires explicit `--allow-host-code`. Use a compatible device and SDK to reload a plan. The optional module keeps registered plugins loaded until process exit. CPU comparisons need the [ONNX Runtime setup](BACKENDS.md#english).

### Build, inspect and compare

Start in the repository root with an unused demo path. Generate an ONNX model and ask the parser which nodes it supports. Build a plan for batch sizes 1 through 64, optimized for 4. Inspect the actual I/O, profile ranges and fused layers. Reuse one feed for each of the two runners.

```sh
python examples/onnxrt/generate.py target/trt-demo
moon run cmd/moontensorcheck -- inspect capability target/trt-demo/baseline.onnx --json
moon run cmd/moontensorcheck -- convert target/trt-demo/baseline.onnx --convert-to trt -o target/trt-demo/demo.engine --trt-min-shapes 'x:[1,2]' --trt-opt-shapes 'x:[4,2]' --trt-max-shapes 'x:[64,2]' --save-timing-cache target/trt-demo/timings.bin
moon run cmd/moontensorcheck -- inspect model target/trt-demo/demo.engine --show layers --save-input-metadata target/trt-demo/inputs.json --json
moon run cmd/moontensorcheck -- run target/trt-demo/baseline.onnx target/trt-demo/demo.engine --threads 1 --shape x 16,2 --iterations 5 --stream --atol 0 --rtol 0 --json
moon run cmd/moontensorcheck -- run target/trt-demo/baseline.onnx --onnxrt --trt --threads 1 --input-shapes 'x:[4,2]' --load-timing-cache target/trt-demo/timings.bin --save-engine target/trt-demo/fixed.plan --iterations 3 --warm-up 1 --atol 0 --rtol 0 --json
```

Expect 5/5 streamed and 3/3 cached matches for this FP32 example. Exact agreement is model-dependent. For a new model, choose tolerances using its reference outputs. `inspect capability` returns 1 for unsupported graphs, with parser diagnostics. An accepted graph still needs a successful build. `inspect model MODEL.onnx --trt` lists the network before optimization. [Export the network for offline viewing](NETWORK.md#english) to inspect layer connections and selected attributes without retaining any weights.

Repeat the min, opt and max groups to build multiple profiles, then select a zero-based `--optimization-profile N`. Without profile groups, `--input-shapes` fixes the supplied inputs. Other dynamic extents default to 1. For a shape tensor, supply values in the profile and use `--values` for execution. CPU and device ports support linear I/O. Device ports also support [channel layouts](TRT_IO.md#run-channel-layouts). The backend handles FP32, FP16, BF16, INT8, UINT8, INT32, INT64 and bool, including data-dependent output sizes. Use [packed sessions](../backend/trt/runner.mbt) to keep raw bytes and preserve integer precision.

Run `moon run examples/trt` for a self-contained MoonBit example. Add `-- --large` to check every element of a 131,073 × 2 output after a smaller inference and session cleanup.

### Polygraphy aliases

For model inspection, `--display-as trt`, `--convert-to trt` and `--trt` select the same TensorRT view. Pick one. To try this without an SDK, use the [saved network](../examples/trt/network.json) and a new output file.

```sh
moon run cmd/moontensorcheck -- inspect model examples/trt/network.json --display-as trt --save-visual network.html --json
```

These [tested spellings](../tests/test_trt_aliases.py) use the same validation as their longer or shorter equivalents. The pool limit applies to `workspace`. Calibration requires `--int8` and tactic recording requires an engine build.

| Polygraphy option | Equivalent option |
| --- | --- |
| `--pool-limit` | `--memory-pool-limit` |
| `--calib-base-cls` | `--calibration-base-class` |
| `--tensor-dtypes` | `--tensor-datatypes` |
| `--all-tensor-dtypes` | `--all-tensor-datatypes` |
| `--load-tactic-replay` | `--load-tactics` |
| `--save-tactic-replay` | `--save-tactics` |

### ONNX parser flags

Choose how TensorRT imports an ONNX graph before engine optimization. The following command writes a Python network template without opening the model or loading TensorRT.

```sh
moon run cmd/moontensorcheck -- template trt-network model.onnx --onnx-flags native_instancenorm enable_plugin_override --plugin-instancenorm -o parse.py
```

`--onnx-flags` replaces the parser mask. The two supported names are case-insensitive. Omit the option to retain the SDK defaults. `--plugin-instancenorm` clears `NATIVE_INSTANCENORM` last, so the example keeps only `ENABLE_PLUGIN_OVERRIDE`. Use trusted plugins and rebuild the optional module to use these flags. A parser without the requested feature fails before reading the graph. DLA-specific flags are unsupported.

Use the same options with `inspect capability`, `inspect model MODEL.onnx --trt`, `convert` or `run MODEL.onnx --trt`. In MoonBit pass `parser=@trt.onnx_parser_options(plugin_instancenorm=true)`. Version-compatible builds and builds targeting other hardware require native InstanceNormalization. They add the native flag to explicit masks and reject `--plugin-instancenorm`. The [offline comparison](../tests/test_trt_parser.py) checks the generated options against Polygraphy. The [device test](../tests/accelerators/test_network.py) compares both engines with CPU output on a compatible installation.

### Builder controls

Generate an editable configuration without installing TensorRT. This example limits inference to one stream and selects two convolution tactic sources. Apply the same flags when building an ONNX model with `convert` or `run --trt`. Use `@trt.config(controls=@trt.builder_controls(max_aux_streams=0))` in MoonBit. Rebuild the optional module before using these controls. The builder checks the values returned by the SDK. The caller rejects missing or inconsistent build metadata before saving the plan.

```sh
moon run cmd/moontensorcheck -- template trt-config -o single.py --max-aux-streams 0 --tiling-optimization-level fast --tactic-sources edge_mask_convolutions jit_convolutions
```

| Setting | Effect |
| --- | --- |
| `--max-aux-streams N` | Set a nonnegative upper limit. Omit it to let TensorRT choose. |
| `--tactic-sources [NAME...]` | Replace the mask. An empty list sets the mask to zero. Supported names are `CUBLAS`, `CUBLAS_LT`, `CUDNN`, `EDGE_MASK_CONVOLUTIONS` and `JIT_CONVOLUTIONS`. |
| `--tiling-optimization-level` | Choose `none`, `fast`, `moderate` or `full`. |
| `--hardware-compatibility-level` | Choose `none`, `ampere_plus` or `same_compute_capability`. Both compatibility modes disable cuBLAS, cuBLASLt and cuDNN tactic sources. |
| `--fp8` and `--direct-io` | Enable the TensorRT 10 FP8 plugin flag or enforce specified boundary formats. FP8 conflicts with strong typing and `ampere_plus`. |
| `--exclude-lean-runtime` | Omit the embedded lean runtime in a `--version-compatible` plan. Deployment must supply a compatible runtime. |
| `--error-on-timing-cache-miss` and `--disable-compilation-cache` | Fail on a missing tactic timing or omit JIT code from the cache. Load a populated cache for reuse. A strict build starts with an empty cache if no file is given. Both flags conflict with tactic recording and replay. |

The [template test](../tests/test_trt_controls.py) compares generated settings with Polygraphy. With the SDK installed, run the following test to verify C++ dispatch and failure handling without a CUDA device. [Device tests](../tests/accelerators/test_tensorrt.py) build separate plans and compare inference on the same inputs.

```sh
cmake -S backend/trt/native -B target/trt-controls -DMTC_TRT_CONTROL_TESTS=ON
cmake --build target/trt-controls --target test_controls --parallel 1
ctest --test-dir target/trt-controls -R '^builder_controls$' --output-on-failure --no-tests=error
```

### Execution memory

Choose [activation storage and weight residency](TRT_MEMORY.md#english) separately. Weight streaming is opt-in and may increase host RAM usage. An engine can use the file reader below with all weights resident on the GPU.

### Streaming engine files

After rebuilding the optional module, `inspect model` and `run` load trusted `.engine` and `.plan` files through TensorRT's [IStreamReaderV2](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/c-api/classnvinfer1_1_1v__1__0_1_1_i_stream_reader_v2.html). This also applies to `@trt.inspect(File(path))` and packed sessions. Use a regular, non-empty file and leave it unchanged while the engine loads. `--stream` controls iteration retention independently.

The inspection command above includes `deserialization` in its JSON. `mode` is `stream` for files, with file `size`, `seeks`, `host_bytes`, `device_bytes` and `staging_bytes`. A seek can cause a region to be read more than once. TensorRT chooses the destinations. Host reads go directly to their destination. Device reads use at most two 512 KiB pinned buffers per active reader and wait for their CUDA events before reuse. The bound excludes the SDK, engine, runtime and operating system caches. See [process measurements](../benchmarks/README.md#engine-loading).

`moon run examples/trt -- --inspect` builds a small engine in memory. Its `mode` is `memory` and `size` counts the supplied bytes. Run `bash tests/native/check.sh` for CPU file tests. To test both host and device callbacks even when an engine only requests host reads, add `-DMTC_TRT_READER_TESTS=ON` to the CMake configuration, rebuild and run `ctest --test-dir target/trt --output-on-failure` on a CUDA device.

### Replay builder choices

Tactic selection uses TensorRT 10's legacy algorithm selector for Polygraphy compatibility. Omit timing-cache flags in this mode. Only replay choices on a compatible network, profile and device. A requested choice that cannot be verified fails the build. Run the next example after the previous section.

```sh
moon run cmd/moontensorcheck -- convert target/trt-demo/baseline.onnx -o target/trt-demo/first.engine --input-shapes 'x:[4,2]' --save-tactics target/trt-demo/first.json
moon run cmd/moontensorcheck -- inspect tactics target/trt-demo/first.json
moon run cmd/moontensorcheck -- convert target/trt-demo/baseline.onnx -o target/trt-demo/replay.engine --input-shapes 'x:[4,2]' --load-tactics target/trt-demo/first.json --save-tactics target/trt-demo/replay.json
moon run cmd/moontensorcheck -- inspect diff-tactics --good target/trt-demo/first.json --bad target/trt-demo/replay.json --json
```

The comparison should return empty `candidates`. To investigate inconsistent builds, use `--dir DIR` with `good` and `bad` subdirectories from [debug sessions](DEBUG.md#english). The report lists algorithms found only in failing runs for a given layer. Confirm each suspect by replaying it. Offline inspection preserves signed 64-bit identifiers and compares tensor layouts.

### Verification

The [hardware suite](../tests/accelerators) requires a working GPU, `MTC_TRT_BRIDGE`, the CPU runtime and the [pinned Python oracle dependencies](../tests/accelerators/requirements.txt). Test the optional backend in a separate Python 3.13 environment with matching libraries. Build the [optional plugin extension](PYTHON_PLUGINS.md#english) before running the full suite. The native module itself has no Python dependency. The [test script](../tests/accelerators/check.sh) runs one file per process so the next suite can reuse the RAM. Pass `test_memory` or `test_layouts` to run a single file.

```sh
bash tests/accelerators/check.sh
python benchmarks/runner.py --backend trt --repeats 51
```

## 简体中文

另见 [INT8 校准](CALIBRATION.md#简体中文)和[重复构建与精度调试](ENGINE_DEBUG.md#简体中文)。可在已标记的引擎上[采集调试张量](TRT_DIAGNOSTICS.md#简体中文)并[查看各层端口的实测值](TRT_TENSOR_INFO.md#简体中文)。也可[打开离线交互图](TRT_VIEWER.md#简体中文)，沿引擎各层追踪实测值。从 0.6 升级后请重新编译 ABI 4 可选模块。

`--trt` 直接构建和运行 TensorRT 引擎。[MoonBit 后端](../backend/trt)按需加载可选的 C++ 模块。`--provider tensorrt` 仍然选择 [ONNX Runtime 的 TensorRT 执行提供程序](BACKENDS.md#简体中文)。离线比较、ONNX 图编辑和策略文件检查均无需 SDK。

### 构建可选模块

实测环境为 Linux x86-64、TensorRT 10.16.1、CUDA 13、兼容的 NVIDIA 驱动、CMake、C++17 和 nlohmann-json。单独安装匹配的 SDK 头文件和库。如果 CMake 找不到它们，将 `MTC_TRT_INCLUDE` 设为包含 `NvInfer.h` 的目录，`MTC_TRT_LIB` 设为 TensorRT、ONNX 解析器和插件库所在目录。动态加载器还需能找到匹配的 CUDA、TensorRT 和 cuDNN 库。请将 `MTC_TRT_BRIDGE` 设为可信的绝对路径。

```sh
cmake -S backend/trt/native -B target/trt -DCMAKE_BUILD_TYPE=Release
cmake --build target/trt --parallel 1
export MTC_TRT_BRIDGE="$PWD/target/trt/libmtc_trt.so"
moon build --release --deny-warn
moon run cmd/moontensorcheck -- inspect runtime --trt --json
```

用 `--python-plugins FILE.py... --allow-python` 在独立工作进程中注册 [TensorRT Python 插件](PYTHON_PLUGINS.md#简体中文)。只加载可信的引擎、模块和插件。引擎可能包含可执行代码。嵌入的主机代码需要显式启用 `--allow-host-code`。加载引擎时需要兼容的设备和 SDK。已注册插件会保留到进程退出。对照 CPU 时请先配置 [ONNX Runtime](BACKENDS.md#简体中文)。

### 构建、检查和对照

在仓库根目录运行以下命令，使用新的演示目录。先生成 ONNX 模型并查询解析器支持的节点。构建批量范围为 1 至 64、针对 4 优化的引擎，查看实际输入输出、形状范围和融合层。两种运行器在每一轮复用相同输入。

```sh
python examples/onnxrt/generate.py target/trt-demo
moon run cmd/moontensorcheck -- inspect capability target/trt-demo/baseline.onnx --json
moon run cmd/moontensorcheck -- convert target/trt-demo/baseline.onnx --convert-to trt -o target/trt-demo/demo.engine --trt-min-shapes 'x:[1,2]' --trt-opt-shapes 'x:[4,2]' --trt-max-shapes 'x:[64,2]' --save-timing-cache target/trt-demo/timings.bin
moon run cmd/moontensorcheck -- inspect model target/trt-demo/demo.engine --show layers --save-input-metadata target/trt-demo/inputs.json --json
moon run cmd/moontensorcheck -- run target/trt-demo/baseline.onnx target/trt-demo/demo.engine --threads 1 --shape x 16,2 --iterations 5 --stream --atol 0 --rtol 0 --json
moon run cmd/moontensorcheck -- run target/trt-demo/baseline.onnx --onnxrt --trt --threads 1 --input-shapes 'x:[4,2]' --load-timing-cache target/trt-demo/timings.bin --save-engine target/trt-demo/fixed.plan --iterations 3 --warm-up 1 --atol 0 --rtol 0 --json
```

本例使用 FP32，流式运行应通过 5 轮，缓存运行应通过 3 轮。其他模型是否能完全一致取决于具体计算，请根据参考输出设置容差。`inspect capability` 遇到不支持的图会输出诊断并返回 1。通过解析后仍须验证能否成功构建。`inspect model MODEL.onnx --trt` 可查看优化前的网络。还可[导出网络并离线查看](NETWORK.md#简体中文)，检查层间连接和部分属性，快照中不含权重。

重复传入最小、最优和最大形状三组参数可构建多套配置。使用从零开始的 `--optimization-profile N` 选择配置。未提供这三组参数时，`--input-shapes` 会将指定输入固定为给定形状，其他动态维默认取 1。形状张量需在配置中指定取值，执行时用 `--values` 提供实际值。支持主机和设备上的线性输入输出，设备端另有[通道布局转换](TRT_IO.md#执行通道布局转换)，类型包括 FP32、FP16、BF16、INT8、UINT8、INT32、INT64 和布尔值，支持由数据决定的输出大小。需要保留原始字节和整数精度时可使用[原始字节接口](../backend/trt/runner.mbt)。

运行 `moon run examples/trt` 可直接执行自带模型的 MoonBit 示例。加上 `-- --large` 后，程序先运行一个 131,073 × 2 的输入，再运行更小的输入，关闭会话后逐个检查首轮输出。

### Polygraphy 参数别名

检查模型时，`--display-as trt`、`--convert-to trt` 和 `--trt` 都选择 TensorRT 视图，三者任选其一。使用[已保存的网络](../examples/trt/network.json)和新的输出文件即可离线体验，无需 SDK。

```sh
moon run cmd/moontensorcheck -- inspect model examples/trt/network.json --display-as trt --save-visual network.html --json
```

以下[已测试的别名](../tests/test_trt_aliases.py)与原参数共用校验逻辑。内存池限制适用于 `workspace`。校准需要 `--int8`，记录策略需要构建引擎。

| Polygraphy 参数 | 等效参数 |
| --- | --- |
| `--pool-limit` | `--memory-pool-limit` |
| `--calib-base-cls` | `--calibration-base-class` |
| `--tensor-dtypes` | `--tensor-datatypes` |
| `--all-tensor-dtypes` | `--all-tensor-datatypes` |
| `--load-tactic-replay` | `--load-tactics` |
| `--save-tactic-replay` | `--save-tactics` |

### ONNX 解析参数

在 TensorRT 优化网络前，可以指定 ONNX 图的导入方式。以下命令生成 Python 网络模板，无需读取模型或加载 TensorRT。

```sh
moon run cmd/moontensorcheck -- template trt-network model.onnx --onnx-flags native_instancenorm enable_plugin_override --plugin-instancenorm -o parse.py
```

`--onnx-flags` 会替换解析器的整组标记，支持上面两个名称，忽略大小写。省略时保留 SDK 默认设置。`--plugin-instancenorm` 最后清除 `NATIVE_INSTANCENORM`，因此示例只保留 `ENABLE_PLUGIN_OVERRIDE`。请先重新构建可选模块，只加载可信插件。若解析器缺少指定的特性，程序在读取图之前报错。暂不支持 DLA 专用标记。

这些选项同样适用于 `inspect capability`、`inspect model MODEL.onnx --trt`、`convert` 和 `run MODEL.onnx --trt`。MoonBit 可传入 `parser=@trt.onnx_parser_options(plugin_instancenorm=true)`。版本兼容或跨硬件兼容构建会为显式标记补上原生 InstanceNormalization，并拒绝 `--plugin-instancenorm`。[离线测试](../tests/test_trt_parser.py)与 Polygraphy 的模板参数对照，[上机测试](../tests/accelerators/test_network.py)在兼容环境中分别用 CPU 输出校验两个引擎。

### 构建参数

无需安装 TensorRT 即可生成可编辑配置。以下示例限制推理只使用一个流，并选择两种卷积算法来源。在 `convert` 或 `run --trt` 中构建 ONNX 模型时可使用相同参数。MoonBit 用户可调用 `@trt.config(controls=@trt.builder_controls(max_aux_streams=0))`。使用新参数前请重新编译可选模块。构建器会核对 SDK 返回值，若构建元数据缺失或不一致，调用方会在保存引擎前报错。

```sh
moon run cmd/moontensorcheck -- template trt-config -o single.py --max-aux-streams 0 --tiling-optimization-level fast --tactic-sources edge_mask_convolutions jit_convolutions
```

| 设置 | 效果 |
| --- | --- |
| `--max-aux-streams N` | 非负辅助流上限。省略时由 TensorRT 选择。 |
| `--tactic-sources [NAME...]` | 替换算法来源掩码。留空时设为零。支持 `CUBLAS`、`CUBLAS_LT`、`CUDNN`、`EDGE_MASK_CONVOLUTIONS` 和 `JIT_CONVOLUTIONS`。 |
| `--tiling-optimization-level` | 可选 `none`、`fast`、`moderate` 或 `full`。 |
| `--hardware-compatibility-level` | 可选 `none`、`ampere_plus` 或 `same_compute_capability`。后两项会禁用 cuBLAS、cuBLASLt 和 cuDNN 算法来源。 |
| `--fp8` 和 `--direct-io` | 启用 TensorRT 10 的 FP8 插件标记，或要求遵守指定的输入输出格式。FP8 与强类型及 `ampere_plus` 冲突。 |
| `--exclude-lean-runtime` | 在 `--version-compatible` 引擎中省略内嵌的精简运行时。部署时需提供兼容的运行时。 |
| `--error-on-timing-cache-miss` 和 `--disable-compilation-cache` | 缺少算法计时记录时失败，或禁止缓存即时编译结果。复用时请加载已有缓存，严格模式省略文件时从空缓存开始。两项均与算法记录和回放冲突。 |

[模板测试](../tests/test_trt_controls.py)会和 Polygraphy 核对生成的设置。安装 SDK 后可用以下命令在没有 CUDA 设备的环境验证 C++ 调用和错误处理。[设备测试](../tests/accelerators/test_tensorrt.py)会分别构建引擎，并用同一份输入比较推理结果。

```sh
cmake -S backend/trt/native -B target/trt-controls -DMTC_TRT_CONTROL_TESTS=ON
cmake --build target/trt-controls --target test_controls --parallel 1
ctest --test-dir target/trt-controls -R '^builder_controls$' --output-on-failure --no-tests=error
```

### 推理显存

[激活值分配与常驻权重预算](TRT_MEMORY.md#简体中文)可分别设置。权重流式加载需要显式启用，并可能增加主机内存用量。权重全部常驻 GPU 时仍可使用下文的文件读取方式。

### 流式加载引擎文件

重新编译可选模块后，`inspect model` 和 `run` 通过 TensorRT 的 [IStreamReaderV2](https://docs.nvidia.com/deeplearning/tensorrt/latest/_static/c-api/classnvinfer1_1_1v__1__0_1_1_i_stream_reader_v2.html) 读取可信的 `.engine` 和 `.plan` 文件。`@trt.inspect(File(path))` 和原始字节会话使用相同路径。请选择非空普通文件，加载期间勿修改文件。`--stream` 单独控制是否保留各轮推理结果。

上面检查命令的 JSON 包含 `deserialization`。文件模式 `mode` 为 `stream`，记录文件大小 `size`、定位次数 `seeks`、读入主机和显存的字节数 `host_bytes` 与 `device_bytes`，以及中转空间 `staging_bytes`。定位后可能重复读取同一片段。TensorRT 决定读取目的地。主机读取直接写到目标地址，显存读取每个活跃读取器最多使用两块 512 KiB 锁页缓冲，等 CUDA 事件完成后再复用。上限只针对中转空间，SDK、引擎、运行时及系统缓存还会占用内存。参见[进程峰值实测](../benchmarks/README.md#引擎加载)。

`moon run examples/trt -- --inspect` 在内存中构建一个小引擎，`mode` 为 `memory`，`size` 为所传字节数。用 `bash tests/native/check.sh` 在 CPU 上验证文件读取。即便具体引擎只请求主机读取，也能独立检查两种地址。为 CMake 配置添加 `-DMTC_TRT_READER_TESTS=ON`，重新编译，在 CUDA 设备上执行 `ctest --test-dir target/trt --output-on-failure`。

### 回放构建策略

为了与 Polygraphy 交换文件，策略选择沿用 TensorRT 10 的旧版算法选择接口。此时请省略计时缓存参数。仅在网络、优化配置和设备兼容时回放。无法确认已选中指定策略时，构建会失败。完成上一节后执行下例。

```sh
moon run cmd/moontensorcheck -- convert target/trt-demo/baseline.onnx -o target/trt-demo/first.engine --input-shapes 'x:[4,2]' --save-tactics target/trt-demo/first.json
moon run cmd/moontensorcheck -- inspect tactics target/trt-demo/first.json
moon run cmd/moontensorcheck -- convert target/trt-demo/baseline.onnx -o target/trt-demo/replay.engine --input-shapes 'x:[4,2]' --load-tactics target/trt-demo/first.json --save-tactics target/trt-demo/replay.json
moon run cmd/moontensorcheck -- inspect diff-tactics --good target/trt-demo/first.json --bad target/trt-demo/replay.json --json
```

预期 `candidates` 为空。排查构建结果不稳定时，可以用 `--dir DIR` 读取[调试命令](DEBUG.md#简体中文)生成的 `good` 和 `bad` 子目录。报告按层列出只在失败样本中出现的算法。可逐一回放验证这些线索。离线检查会保留完整的有符号 64 位编号，并同时比较张量布局。

### 验证

[硬件测试](../tests/accelerators)需要可用的 GPU、`MTC_TRT_BRIDGE`、CPU 运行库和[固定版本的 Python 对照依赖](../tests/accelerators/requirements.txt)。建议单独使用 Python 3.13 环境并匹配底层库版本。执行完整测试前请构建[可选插件扩展](PYTHON_PLUGINS.md#简体中文)。原生模块本身不依赖 Python 包。[测试脚本](../tests/accelerators/check.sh)逐个启动进程，前一组释放内存后再运行下一组。可传入 `test_memory` 或 `test_layouts` 单独运行指定文件。

```sh
bash tests/accelerators/check.sh
python benchmarks/runner.py --backend trt --repeats 51
```

# TensorRT debug tensors

[English](#english) · [简体中文](#简体中文)

## English

Use debug tensors to check an intermediate value while keeping the same engine outputs. A regular [output selection](NETWORK.md#select-intermediate-tensorrt-outputs) changes the network's output bindings. Debug callbacks can be disabled on the same plan at inference time. Both options require a new build if the original plan has no marked tensors.

### Trace a Relu

[Rebuild the optional module](TENSORRT.md#build-the-optional-module) with TensorRT 10.16. Use a fresh `target/trace` directory and run the following commands from the repository root. Python needs ONNX to generate the model.

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
python examples/onnxrt/generate.py target/trace
$cli inspect model target/trace/changed.onnx --trt --mark-debug positive --json
$cli convert target/trace/changed.onnx -o target/trace/trace.engine --mark-debug positive --decomposable-attentions --trt-min-shapes 'x:[1,2]' --trt-opt-shapes 'x:[2,2]' --trt-max-shapes 'x:[4,2]' --builder-optimization-level 0 --json
$cli inspect model target/trace/trace.engine --json
$cli run target/trace/trace.engine --shape x 4,2 --iterations 2 --debug-tensor-limit 32 --save-outputs target/trace/values.json --polygraphy --json
$cli run target/trace/trace.engine --shape x 4,2 --debug-tensor-limit 0 --json
_build/native/release/build/examples/trt/diagnostics/diagnostics.exe target/trace/trace.engine
```

The model maps `x` to `positive = Relu(x)`, adds 0.125 to obtain `y` and returns `y` and its row sums. Confirm that `diagnostics.mark_debug` contains `positive` and that the engine has two outputs. Each iteration of the first run adds a third result, `positive`. The second run returns only `y` and `sum`. The [MoonBit example](../examples/trt/diagnostics/main.mbt) checks that the captured sizes are `[8,32,16]` bytes at batches `[1,4,2]` and reads all three tensors after closing the session.

### Select what to capture

- `--mark-debug NAME...` marks exact tensor names during parsing. A mark can prevent a layer fusion. An unknown or ambiguous tensor fails before publishing the engine. Repeated updates to a name in one inference retain the most recent value. An ordinary engine output keeps its original binding.
- `--mark-unfused-tensors-as-debug-tensors` allows the optimizer to fuse layers. TensorRT chooses which remaining tensors to report and may use internal inspector names. The available names can vary by plan and by iteration. Neither flag retrofits a serialized engine.
- `--decomposable-attentions` lets the SDK choose multiple kernels when a fused attention kernel is unavailable. See `diagnostics.attention_inputs` for the affected attention boundaries. The example has none. [The SDK test](../tests/accelerators/attention.cpp) creates an actual attention network and checks the fallback flag.

### Limit memory

`--debug-tensor-limit` accepts a nonnegative integer in bytes, optionally followed by `B`, `K`, `M` or `G` (binary units). The default is 8 MiB per inference and `0` disables collection. The largest permitted value is 2³¹ − 1 bytes. A larger capture fails the inference, so no incomplete comparison can pass. The limit covers raw debug data in the listener. It excludes ordinary outputs, unpacked copies and saved results. Use `--stream` for long comparisons that need no saved output history. Up to 4,096 distinct names and 1 MiB of name bytes are accepted per inference.

In MoonBit, pass `@trt.diagnostics(mark_debug=["positive"])` to `@trt.config(diagnostics~)` or `@trt.network(source, diagnostics~)`. Load the plan with `@trt.options(debug_tensor_limit=32)`. Query `session.memory_stats()` for `debug_tensor_bytes`. The listener copies data before TensorRT releases the callback address, resets at every inference and accepts the runner's supported byte-addressable types. A callback can synchronize its stream, so disable capture for latency measurements.

[GPU tests](../tests/accelerators/test_diagnostics.py) exchange plans and values with Polygraphy 0.53.6 and verify trusted Python plugins. For the optional SDK checks configure CMake with `-DMTC_TRT_TESTS=ON` and use `ctest --test-dir target/trt --output-on-failure` after building.

## 简体中文

调试张量适合在保留原引擎输出的同时检查中间结果。普通的[中间输出选择](NETWORK.md#选择-tensorrt-中间输出)会改变网络的输出绑定。调试回调可以在同一个引擎上按需开关。如果原始引擎没有标记所需张量，需要重新构建。

### 跟踪 Relu

先使用 TensorRT 10.16 [重新构建可选模块](TENSORRT.md#构建可选模块)。在仓库根目录执行以下命令，使用新的 `target/trace` 目录。生成样例模型需要在 Python 环境中安装 ONNX。

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
python examples/onnxrt/generate.py target/trace
$cli inspect model target/trace/changed.onnx --trt --mark-debug positive --json
$cli convert target/trace/changed.onnx -o target/trace/trace.engine --mark-debug positive --decomposable-attentions --trt-min-shapes 'x:[1,2]' --trt-opt-shapes 'x:[2,2]' --trt-max-shapes 'x:[4,2]' --builder-optimization-level 0 --json
$cli inspect model target/trace/trace.engine --json
$cli run target/trace/trace.engine --shape x 4,2 --iterations 2 --debug-tensor-limit 32 --save-outputs target/trace/values.json --polygraphy --json
$cli run target/trace/trace.engine --shape x 4,2 --debug-tensor-limit 0 --json
_build/native/release/build/examples/trt/diagnostics/diagnostics.exe target/trace/trace.engine
```

样例先计算 `positive = Relu(x)`，加上 0.125 得到 `y`，再输出 `y` 及各行之和。先看 `diagnostics.mark_debug` 中是否包含 `positive`，再确认引擎只有两个输出。第一次运行每轮会多收到一个 `positive`，第二次运行只返回 `y` 和 `sum`。[MoonBit 示例](../examples/trt/diagnostics/main.mbt)检查批大小为 `[1,4,2]` 时捕获的数据量依次为 `[8,32,16]` 字节，关闭会话后再逐个核对保存的张量。

### 选择采集内容

- `--mark-debug NAME...` 在解析时按完整的张量名称标记，可能阻止部分层融合。找不到名称或存在歧义时，构建会在写出引擎前失败。同一轮内同名调试值保留最后一次更新，常规输出保持原有绑定。
- `--mark-unfused-tensors-as-debug-tensors` 允许正常融合，由 TensorRT 决定报告哪些剩余张量。名称可能来自引擎检查器内部，不同引擎或轮次的结果也可能不同。两种标记均无法直接加到已有引擎上。
- `--decomposable-attentions` 允许 SDK 在缺少融合注意力内核时改用多个内核。`diagnostics.attention_inputs` 记录受影响的注意力边界层。本例没有此类层。[SDK 测试](../tests/accelerators/attention.cpp)会创建真实的注意力网络并检查回退开关。

### 限制内存

`--debug-tensor-limit` 接受非负整数，可加 `B`、`K`、`M`、`G` 二进制单位后缀。默认每轮 8 MiB，`0` 关闭采集，最大为 2³¹ − 1 字节。超限会明确报错，避免把不完整的比较判成通过。预算只统计监听器保存的原始调试数据，常规输出、解包副本和已保存的结果另计。多轮比较无需保存全部结果时可使用 `--stream`。每轮最多接受 4,096 个不同名称，名称总长度最多 1 MiB。

MoonBit 中用 `@trt.diagnostics(mark_debug=["positive"])` 设置标记，再传入 `@trt.config(diagnostics~)` 或 `@trt.network(source, diagnostics~)`。通过 `@trt.options(debug_tensor_limit=32)` 设置加载参数，从 `session.memory_stats()` 读取 `debug_tensor_bytes`。监听器会在回调地址失效前复制数据，每轮开始前清空，支持运行器可按字节访问的类型。回调可能触发流同步，测延迟时建议关闭采集。

[GPU 测试](../tests/accelerators/test_diagnostics.py)与 Polygraphy 0.53.6 双向交换引擎、核对数值并验证可信 Python 插件。若需验证 SDK 层，可在配置 CMake 时添加 `-DMTC_TRT_TESTS=ON`，构建后执行 `ctest --test-dir target/trt --output-on-failure`。

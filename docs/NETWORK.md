# TensorRT network visualization

[English](#english) · [简体中文](#简体中文)

## English

Use `convert --convert-to onnx-like-trt-network` to see how the TensorRT parser interpreted a model **before** optimization. The `.onnx` file is for viewing only. It contains TensorRT operator names and omits weight data. Keep the original model for building or inference. To inspect a built plan, use [engine inspection](TENSORRT.md#build-inspect-and-compare).

To view a parsed network or an optimized engine directly in HTML, [export it with `--save-visual`](TRT_VIEWER.md#english).

### Open a saved network on a CPU

Start at the repository root with a new `target/view` directory. The [two-layer fixture](../examples/trt/network.json) needs only the MoonBit CLI. No SDK, CUDA, ONNX Runtime or Python package is required.

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
mkdir -p target
mkdir target/view
$cli convert examples/trt/network.json --convert-to onnx-like-trt-network -o target/view/ranking.onnx --json
$cli inspect model target/view/ranking.onnx --graph --json --save-visual target/view/ranking.html
```

Open `target/view/ranking.html` locally. Follow `scores` of shape `[-1,4]` through `ACTIVATION` and `TOPK`. Both `best` (float32) and `index` (int32) have shape `[-1,1]`, where `-1` is a dynamic dimension. The conversion reports `visualization_only: true`. It refuses to replace an existing output.

### Capture and replay a network

Continue in the same shell after [building the optional module](TENSORRT.md#build-the-optional-module). Use the matching module from this checkout, an NVIDIA GPU and the [example generator's dependencies](../examples/onnxrt). Use only trusted plugins. The exported JSON may contain private tensor and layer names.

```sh
python examples/onnxrt/generate.py target/view/demo
$cli convert target/view/demo/changed.onnx --convert-to onnx-like-trt-network -o target/view/live.onnx --json
$cli inspect model target/view/demo/changed.onnx --trt --show layers --json > target/view/network.json
$cli convert target/view/network.json --convert-to onnx-like-trt-network -o target/view/replay.onnx
cmp target/view/live.onnx target/view/replay.onnx
$cli inspect model target/view/replay.onnx --graph --save-visual target/view/replay.html
```

The first conversion parses ONNX directly. The second uses only the saved JSON. A silent `cmp` means the two files are byte-identical. For a remote review, send the JSON to a CPU host and run just the replay and inspection commands there. Use a fresh destination for the shell redirection as well.

The capture must include `--show layers --json`. It preserves layer order, tensor connections, shapes, element types and selected parameters, including reduction axes, activation types and convolution strides. Some layers have no exported parameters. No engine is built. Apply parser or plugin options only when reading a live model. For MoonBit, pass `@trt.network(File(path), attributes=true)` to `@trt.onnx_like_from_network`, or provide its JSON result offline. See the [SDK comparisons](../tests/accelerators/test_network.py) and [CPU checks](../tests/test_network_snapshot.py).

### Select intermediate TensorRT outputs

Use the parsed network above to check whether a conversion error appears before or after an addition. Inspect all eligible outputs except `y`, build an engine that returns the activation and row sum, then compare it to the same two ONNX Runtime outputs. Use the current SDK module and configure the [ONNX Runtime library](BACKENDS.md#english).

```sh
$cli inspect model target/view/demo/changed.onnx --trt --trt-outputs '*' --trt-exclude-outputs y --json
$cli convert target/view/demo/changed.onnx --convert-to trt -o target/view/probe.engine --trt-outputs-by-type activation reduce --input-shapes 'x:[4,2]' --json
$cli run target/view/demo/changed.onnx target/view/probe.engine --onnx-outputs positive sum --shape x 4,2 --iterations 3 --stream --threads 1 --atol 0 --rtol 0 --json
$cli run target/view/demo/changed.onnx --onnxrt --trt --onnx-outputs positive sum --trt-outputs-by-type activation reduce --shape x 4,2 --iterations 3 --stream --threads 1 --atol 0 --rtol 0 --json
```

Check that `selected_outputs` contains `positive` and `sum`, and that all three iterations pass. The two runners use the same inputs. `--onnx-outputs` edits the ONNX graph in memory, while `--trt-outputs` works on TensorRT tensor names after parsing. The last command builds the TensorRT engine in memory. When both selectors are given, ONNX Runtime or PluginRef sees the ONNX output edits. TensorRT parses the model with the same bounds and precision edits, then applies its own selectors. The original files are unchanged.

Use `--trt-outputs 'pos*' sum` for names or shell-style patterns. Quote wildcards. A single `'*'` or `mark all` skips constants, shape layers and internal loop or conditional results. Alternatively, `--trt-outputs-by-type` selects case-insensitive TensorRT layer types in the specified order. `--trt-exclude-outputs` applies last, using the original outputs when provided alone. Duplicates are removed in first-match order. A missing literal name, an absent layer type or an empty final selection is an error.

Apply [I/O datatypes and formats](TRT_IO.md#english) to the final set of ports. Selections apply to a live ONNX parser and to newly built engines, including [Python plugins](PYTHON_PLUGINS.md#english). A saved JSON snapshot or serialized engine cannot be relabeled by these flags. Marking many intermediate layers can change fusion, timing and memory use. Choose a small subset when debugging large models. The MoonBit equivalent is `let outputs = @trt.select_outputs(names=["pos*", "sum"])` with `@trt.network(File(path), outputs~)` or `@trt.config(outputs~)`. See the [cross-tool checks](../tests/accelerators/test_outputs.py).

## 简体中文

用 `convert --convert-to onnx-like-trt-network` 查看 TensorRT 解析器在优化前如何理解模型。导出的 `.onnx` **仅供可视化**，包含 TensorRT 专有算子名，不包含权重数据。请保留原模型用于构建或推理。已有引擎的优化结果可从[引擎检查](TENSORRT.md#构建检查和对照)查看。

要直接在 HTML 中查看解析后的网络或优化后的引擎，可[用 `--save-visual` 导出交互图](TRT_VIEWER.md#简体中文)。

### 在 CPU 上查看已保存的网络

从仓库根目录开始，使用新的 `target/view` 目录。[两层网络样例](../examples/trt/network.json)只需 MoonBit CLI，无需安装 SDK、CUDA、ONNX Runtime 或 Python 包。

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
mkdir -p target
mkdir target/view
$cli convert examples/trt/network.json --convert-to onnx-like-trt-network -o target/view/ranking.onnx --json
$cli inspect model target/view/ranking.onnx --graph --json --save-visual target/view/ranking.html
```

在本地打开 `target/view/ranking.html`，沿着形状为 `[-1,4]` 的 `scores` 输入依次查看 `ACTIVATION` 和 `TOPK`。两个输出 `best`（float32）与 `index`（int32）的形状均为 `[-1,1]`，其中 `-1` 表示动态维度。转换结果会标出 `visualization_only: true`，目标文件已存在时会拒绝覆盖。

### 导出并回放网络

在同一个终端中继续操作。先按[可选模块构建说明](TENSORRT.md#构建可选模块)编译当前版本，准备好 NVIDIA GPU 和[样例生成器的依赖](../examples/onnxrt)。只加载可信插件。导出的 JSON 可能含有内部张量名和层名，请在分享前检查。

```sh
python examples/onnxrt/generate.py target/view/demo
$cli convert target/view/demo/changed.onnx --convert-to onnx-like-trt-network -o target/view/live.onnx --json
$cli inspect model target/view/demo/changed.onnx --trt --show layers --json > target/view/network.json
$cli convert target/view/network.json --convert-to onnx-like-trt-network -o target/view/replay.onnx
cmp target/view/live.onnx target/view/replay.onnx
$cli inspect model target/view/replay.onnx --graph --save-visual target/view/replay.html
```

第一次转换直接解析 ONNX，第二次只读取保存的 JSON。`cmp` 静默成功表示两份文件逐字节一致。异地排查时，可以只把 JSON 交给使用 CPU 的同事，在对方机器上执行回放和查看命令。请确保重定向写入的 JSON 路径也是新的。

导出时请同时指定 `--show layers --json`。快照保留层顺序、张量连接、形状、数据类型和部分参数，例如归约轴、激活类型和卷积步长。部分层只保留结构信息。整个过程无需构建引擎，解析器和插件选项只在读取原模型时使用。MoonBit 代码可将 `@trt.network(File(path), attributes=true)` 的返回值传给 `@trt.onnx_like_from_network`，也可离线传入保存的 JSON。详见 [SDK 对照测试](../tests/accelerators/test_network.py)和 [CPU 测试](../tests/test_network_snapshot.py)。

### 选择 TensorRT 中间输出

要定位转换误差出现在加法之前还是之后，可继续使用上面生成的网络。先查看除 `y` 以外的可选层输出，再构建一个只返回激活结果和行和的引擎，最后用 ONNX Runtime 对照同名输出。请使用当前版本的 SDK 模块，并配置好 [ONNX Runtime 库](BACKENDS.md#简体中文)。

```sh
$cli inspect model target/view/demo/changed.onnx --trt --trt-outputs '*' --trt-exclude-outputs y --json
$cli convert target/view/demo/changed.onnx --convert-to trt -o target/view/probe.engine --trt-outputs-by-type activation reduce --input-shapes 'x:[4,2]' --json
$cli run target/view/demo/changed.onnx target/view/probe.engine --onnx-outputs positive sum --shape x 4,2 --iterations 3 --stream --threads 1 --atol 0 --rtol 0 --json
$cli run target/view/demo/changed.onnx --onnxrt --trt --onnx-outputs positive sum --trt-outputs-by-type activation reduce --shape x 4,2 --iterations 3 --stream --threads 1 --atol 0 --rtol 0 --json
```

确认 `selected_outputs` 包含 `positive` 和 `sum`，且三轮比较全部通过。两个运行器复用相同的输入。`--onnx-outputs` 在内存中修改 ONNX 图，`--trt-outputs` 按解析后的 TensorRT 张量名称选择输出。最后一条命令在内存里构建引擎。两组选择参数同时给出时，ONNX Runtime 或 PluginRef 使用修改了输出的 ONNX 图，TensorRT 只共用上限和精度变换，解析后再选择自己的输出。原始文件保持不变。

用 `--trt-outputs 'pos*' sum` 指定名称或通配模式。请给通配符加引号。单独使用 `'*'` 或 `mark all` 时跳过常量、形状层及循环或条件分支的内部结果。也可用 `--trt-outputs-by-type` 按指定顺序选择 TensorRT 层类型，类型名忽略大小写。`--trt-exclude-outputs` 最后执行，单独使用时从原输出中排除。重复命中以首次为准。不存在的明确名称、没有对应输出的层类型或空的最终选择都会报错。

可为选定的端口设置[输入输出类型和布局](TRT_IO.md#简体中文)。这些选项适用于实时解析的 ONNX 网络和新构建的引擎，包括[使用 Python 插件](PYTHON_PLUGINS.md#简体中文)的场景。已保存的 JSON 快照和已构建的引擎无法重新指定输出。标记大量中间层会影响算子融合、耗时和内存占用，排查大模型时请优先选择少数层。MoonBit 可用 `let outputs = @trt.select_outputs(names=["pos*", "sum"])`，再通过 `@trt.network(File(path), outputs~)` 或 `@trt.config(outputs~)` 传入。详见[跨工具对照测试](../tests/accelerators/test_outputs.py)。

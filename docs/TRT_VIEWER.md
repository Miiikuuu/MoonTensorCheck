# TensorRT graph viewer

[English](#english) · [简体中文](#简体中文)

## English

### Follow a tensor on a CPU

Which layer produced `scores` and which layer used it? With the [example layers](../examples/trt/layers.json) and [saved results](../examples/runs/three.json), you can trace that tensor without an NVIDIA GPU, TensorRT or Python. Start from the repository root with unused output names.

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
mkdir -p target
$cli inspect model examples/trt/layers.json --trt --combine-tensor-info examples/runs/three.json --save-layer-info target/measured.json --save-visual target/engine.html --json
$cli inspect model target/measured.json --trt --save-visual target/replay.html --json
$cli inspect model examples/trt/network.json --trt --save-visual target/network.html --json
```

1. Open `target/engine.html` in a browser. The overview reports measurements for three of four ports. `logits` has no recorded value.
2. Press `/`, type `scores` and press Enter. The `activation` output has a minimum of 2, an average of 2.5 and a maximum of 3. Follow `→ winner` to its consumer. Both ports display the same measurement.
3. Choose **Missing data** to find layers with at least one unmeasured port. **NaN / Inf** restricts results to layers with nonfinite measurements. Use Shift+Enter for the previous match and Escape to return to the overview.

`target/replay.html` restores the same graph from the annotated layer file alone. `target/network.html` shows a separate [parsed network](NETWORK.md#english) with `ACTIVATION · RELU` and `TOPK · MAX`. You can search for either the layer type or its operation.

### Compare a network and its optimized engine

After [building the optional module](TENSORRT.md#build-the-optional-module), install ONNX for the generator and continue in the same shell. Use a trusted engine and new paths. Shell redirection to `target/plan.json` replaces that file if it exists.

```sh
python examples/onnxrt/generate.py target/view-models
$cli inspect model target/view-models/changed.onnx --trt --save-visual target/parsed.html --json
$cli convert target/view-models/changed.onnx -o target/view.engine --input-shapes 'x:[4,2]' --profiling-verbosity detailed --builder-optimization-level 0
$cli run target/view.engine --shape x 4,2 --save-outputs target/view-values.json --polygraphy
$cli inspect model target/view.engine --combine-tensor-info target/view-values.json --save-visual target/plan.html --json > target/plan.json
$cli inspect model target/plan.json --trt --save-visual target/restored.html --json
```

Compare `parsed.html` and `plan.html`. The builder may fuse several network layers into one operation. Click an engine layer to see its ports, tactic and source metadata when available. Open an optimization profile to see its input bounds. A dynamic dimension such as `-1` belongs to the engine. The shape in the **Sample** row describes the actual inference.

### What the files contain

- `--save-visual` requests layer details. The HTML runs offline and contains names, shapes, selected attributes and any attached statistics. Review it before sharing. The viewer does not embed engine bytes, trained weights or raw output arrays.
- The full JSON report preserves input and output modes, device memory and profile ranges. A layer dump from `--save-layer-info` may only list bindings by name. The viewer shows those names together and leaves ambiguous connections unlinked.
- [Measurements](TRT_TENSOR_INFO.md#english) use exact names from the first runner and iteration. Enable [debug captures](TRT_DIAGNOSTICS.md#english) to collect more intermediates. The optimized engine can rename them. Check **Unmatched tensors** in the overview.
- Call `@trt.visualize(report)` in native MoonBit. It accepts the complete engine report, its `inspector` object or parsed network JSON. See the [offline checks](../tests/test_trt_viewer.py) and [live Polygraphy comparison](../tests/accelerators/test_viewer.py).

## 简体中文

### 在 CPU 上追踪一个张量

`scores` 由哪一层产生，又被哪一层使用？用仓库里的[两层示例](../examples/trt/layers.json)和[运行结果](../examples/runs/three.json)即可追踪，无需 NVIDIA 显卡、TensorRT 或 Python。在仓库根目录执行以下命令，输出文件请选择未使用的路径。

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
mkdir -p target
$cli inspect model examples/trt/layers.json --trt --combine-tensor-info examples/runs/three.json --save-layer-info target/measured.json --save-visual target/engine.html --json
$cli inspect model target/measured.json --trt --save-visual target/replay.html --json
$cli inspect model examples/trt/network.json --trt --save-visual target/network.html --json
```

1. 用浏览器打开 `target/engine.html`。概览显示 4 个端口里有 3 个具备实测数据，`logits` 没有采集值。
2. 按 `/`，输入 `scores` 并回车。`activation` 的输出最小值为 2，均值为 2.5，最大值为 3。点击 `→ winner` 跳转到使用它的下一层，两个端口应显示相同的统计值。
3. 选择 **Missing data** 查找至少一个端口缺少实测数据的层。选择 **NaN / Inf** 查找出现非有限值的层。按 Shift+Enter 回到上一个匹配项，按 Escape 返回概览。

`target/replay.html` 仅用已标注的层文件就能复现同一张图。`target/network.html` 展示另一个[解析后的网络](NETWORK.md#简体中文)，包含 `ACTIVATION · RELU` 和 `TOPK · MAX`，可以按层类型或具体操作搜索。

### 对比网络和优化后的引擎

[构建可选模块](TENSORRT.md#构建可选模块)，安装生成示例所需的 ONNX，然后在同一终端继续。仅使用可信引擎，输出请选择新路径。Shell 重定向会覆盖已有的 `target/plan.json`。

```sh
python examples/onnxrt/generate.py target/view-models
$cli inspect model target/view-models/changed.onnx --trt --save-visual target/parsed.html --json
$cli convert target/view-models/changed.onnx -o target/view.engine --input-shapes 'x:[4,2]' --profiling-verbosity detailed --builder-optimization-level 0
$cli run target/view.engine --shape x 4,2 --save-outputs target/view-values.json --polygraphy
$cli inspect model target/view.engine --combine-tensor-info target/view-values.json --save-visual target/plan.html --json > target/plan.json
$cli inspect model target/plan.json --trt --save-visual target/restored.html --json
```

对比 `parsed.html` 和 `plan.html`。构建器可能把多个网络层融合为一个操作。点击引擎层即可查看端口，以及检查器提供的策略和来源信息。展开优化配置可查看输入形状范围。`-1` 等动态维度属于引擎声明，**Sample** 一行显示本次运行的实际形状。

### 文件内容与限制

- `--save-visual` 自动请求层详情。HTML 可离线打开，包含名称、形状、部分属性和已附加的统计值。分享前请先确认内容。查看器不会嵌入引擎二进制、模型权重或原始输出数组。
- 完整 JSON 报告保留输入输出方向、设备内存及各优化配置的形状范围。`--save-layer-info` 保存的文件可能只含绑定名称，查看器会一起列出这些名称。若同名张量来自多个层，页面会标明歧义并省略有歧义的连线。
- [实测统计](TRT_TENSOR_INFO.md#简体中文)按第一个运行器的第一轮精确匹配名称。可开启[调试采集](TRT_DIAGNOSTICS.md#简体中文)获取中间张量。优化可能改变名称，记得查看概览中的 **Unmatched tensors**。
- 原生 MoonBit 可调用 `@trt.visualize(report)`，传入完整引擎报告、其中的 `inspector` 对象或解析后的网络 JSON。参见[离线验证](../tests/test_trt_viewer.py)和[实机 Polygraphy 对照](../tests/accelerators/test_viewer.py)。

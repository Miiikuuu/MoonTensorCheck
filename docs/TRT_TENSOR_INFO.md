# Measurements on TensorRT layers

[English](#english) · [简体中文](#简体中文)

## English

### Inspect saved layers on a CPU

Use `--combine-tensor-info` to see the range at a tensor's producer and each consumer. The [two-layer example](../examples/trt/layers.json) is a small, illustrative inspector document. Run these commands from the repository root. They need the native CLI only.

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
$cli inspect model examples/trt/layers.json --trt --show layers --combine-tensor-info examples/runs/three.json --json
```

Look at `inspector.Layers[0].Outputs[0].TensorStatistics`. The first `reference` result in [three.json](../examples/runs/three.json) contains scores 2 and 3. Their minimum, maximum and average are 2, 3 and 2.5. The next layer receives the same values. Two names matched three of the four ports. The input `logits` was never recorded and has no measurement.

### Collect measurements on a GPU

[Build the optional module](TENSORRT.md#build-the-optional-module) and install ONNX for the example generator. Continue in the same shell with a new `target/observed` directory. Use trusted plans and plugins only.

```sh
python examples/onnxrt/generate.py target/observed
$cli convert target/observed/changed.onnx -o target/observed/model.engine --input-shapes 'x:[4,2]' --profiling-verbosity detailed --mark-unfused-tensors-as-debug-tensors --builder-optimization-level 0
$cli run target/observed/model.engine --shape x 4,2 --save-outputs target/observed/results.json --polygraphy
$cli inspect model target/observed/model.engine --save-layer-info target/observed/layers.json --combine-tensor-info target/observed/results.json --json
$cli inspect model target/observed/layers.json --trt --show layers --combine-tensor-info target/observed/results.json --json
```

The fourth command inspects the live engine and saves just the annotated layers. The last command replays those layers and the saved outputs without opening the engine. The `inspector` objects should match. Both an inspector dump and the full inspection report work as JSON inputs. Use a new output path for each save.

To navigate the measured graph offline, [export the inspector as HTML](TRT_VIEWER.md#english).

### Interpret the report

- Build with `--profiling-verbosity detailed`. Use `--show layers`, `--show all` or `--save-layer-info FILE`. [Debug callbacks](TRT_DIAGNOSTICS.md#english) can expose intermediate tensors. Fusion and optimization can change names. Only exact, case-sensitive matches receive statistics. Check `TensorInfo.unmatched_tensors` before drawing conclusions.
- Like Polygraphy, use the first runner's first iteration. Each port retains its engine dimensions. `TensorStatistics` contains the actual sample shape, dtype, element count, `min`, `max` and `avg`. The CLI also accepts one tensor set in JSON or NPZ, or one NPY array named `array`. A directory loads just the first visible supported file in lexical order. The CLI validates the entire selected file and [reads large run matrices in batches](INDEXED_RUNS.md#english).
- The average uses compensated double-precision summation. Small differences from NumPy's native precision are possible. Empty arrays produce null statistics. NaN propagates through all three statistics. Both infinity signs together give a NaN average. Nonfinite results use the strings `NaN`, `Inf` and `-Inf`.
- The native MoonBit API `@trt.combine_tensor_info(inspector, dataset)` returns a new document. Reapplying it refreshes the measurements and removes obsolete annotations. See the [offline tests](../tests/test_trt_tensor_info.py) and [Polygraphy engine comparisons](../tests/accelerators/test_tensor_info.py).

## 简体中文

### 在 CPU 上检查已保存的层信息

用 `--combine-tensor-info` 查看一个张量在输出端和各个输入端的取值范围。仓库提供了一个[两层示例](../examples/trt/layers.json)，用于演示检查器的结构。在仓库根目录运行以下命令，只需原生命令行工具。

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
$cli inspect model examples/trt/layers.json --trt --show layers --combine-tensor-info examples/runs/three.json --json
```

查看 `inspector.Layers[0].Outputs[0].TensorStatistics`。[three.json](../examples/runs/three.json) 中 `reference` 第一轮的分数为 2 和 3，最小值为 2，最大值为 3，平均值为 2.5。下一层的输入也会显示这组统计量。两个名称匹配了四个端口中的三个，未采集的 `logits` 输入没有统计值。

### 在 GPU 上采集数据

先[构建可选模块](TENSORRT.md#构建可选模块)，并为样例生成器安装 ONNX。在同一终端继续执行以下命令，使用新的 `target/observed` 目录。仅加载可信引擎和插件。

```sh
python examples/onnxrt/generate.py target/observed
$cli convert target/observed/changed.onnx -o target/observed/model.engine --input-shapes 'x:[4,2]' --profiling-verbosity detailed --mark-unfused-tensors-as-debug-tensors --builder-optimization-level 0
$cli run target/observed/model.engine --shape x 4,2 --save-outputs target/observed/results.json --polygraphy
$cli inspect model target/observed/model.engine --save-layer-info target/observed/layers.json --combine-tensor-info target/observed/results.json --json
$cli inspect model target/observed/layers.json --trt --show layers --combine-tensor-info target/observed/results.json --json
```

第四条命令检查实际引擎，只将标注后的层信息保存到文件。最后一条命令读取层信息和运行结果，无需加载引擎。两次输出的 `inspector` 对象应一致。离线检查接受单独的层信息或完整检查报告，保存时请选用新路径。

可以[将检查结果导出为 HTML](TRT_VIEWER.md#简体中文)，离线追踪各端口的实测数据。

### 解读报告

- 构建时设置 `--profiling-verbosity detailed`，检查时使用 `--show layers`、`--show all` 或 `--save-layer-info FILE`。[调试回调](TRT_DIAGNOSTICS.md#简体中文)可以采集中间张量。融合和优化可能改变名称，只有名称及大小写完全一致的端口才会标注。先检查 `TensorInfo.unmatched_tensors` 确认是否有遗漏。
- 与 Polygraphy 相同，默认取第一个运行器的第一轮。原端口的引擎维度保持不变，`TensorStatistics` 记录实测形状、类型、元素数、最小值、最大值和平均值。也可传入一组 JSON 或 NPZ 张量，或一个名称按 `array` 处理的 NPY 数组。目录只读取按字典序排列的第一个非隐藏有效扩展名文件，选中的文件会完整校验，大型结果矩阵可[分批读取](INDEXED_RUNS.md#简体中文)。
- 平均值使用双精度补偿求和，可能与 NumPy 原始精度略有差异。空数组的三项统计值均为 null，含 NaN 的数组三项均为 NaN。正负无穷同时出现时，平均值为 NaN。非有限值使用 `NaN`、`Inf`、`-Inf` 字符串表示。
- 原生 MoonBit 接口 `@trt.combine_tensor_info(inspector, dataset)` 返回新文档。重复标注时会更新统计量并清掉失效的旧值。参见[离线测试](../tests/test_trt_tensor_info.py)和[实际引擎对照](../tests/accelerators/test_tensor_info.py)。

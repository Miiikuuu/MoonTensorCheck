# Plugin matching, replacement and tuning

[English](#english) · [简体中文](#简体中文)

## English

### Remove redundant copies and check the result

Run from the repository root with a fresh destination, the [CPU dependencies](../tests/backends/requirements.txt) and [ONNX Runtime](BACKENDS.md#english). An inference engineer has a model with two `Identity → LeakyRelu` chains. Both intermediate `h` and final `y` are public outputs. The [rule](../examples/plugins/rules/Leaky/pattern.json) removes each copy while preserving the two different slopes.

```sh
python examples/plugins/generate.py target/plugins-demo
moon run cmd/moontensorcheck -- plugin list target/plugins-demo/activations.onnx --plugin-dir examples/plugins/rules --json
moon run cmd/moontensorcheck -- plugin match target/plugins-demo/activations.onnx --plugin-dir examples/plugins/rules -o target/plugins-demo/matches.yaml
moon run cmd/moontensorcheck -- plugin replace target/plugins-demo/activations.onnx --config target/plugins-demo/matches.yaml --verify -o target/plugins-demo/edited.onnx
moon run cmd/moontensorcheck -- run target/plugins-demo/activations.onnx target/plugins-demo/edited.onnx --dim batch 8 --iterations 3 --range -3 2 --atol 0 --rtol 0 --json
```

Expect two matches, slopes 0.25 and 0.125 in `matches.yaml`, and three exact matches on inputs containing positive and negative values. `--verify` checks whether ONNX Runtime can load the graph. The separate `run` checks its values. To limit the edits, pass `--include NAME...` or `--exclude NAME...` to select plugin directories.

### Measure individual occurrences

```sh
moon run cmd/moontensorcheck -- plugin autotune target/plugins-demo/activations.onnx --load-config-yaml target/plugins-demo/matches.yaml --onnxrt --optimization disabled --input-shapes 'x:[8,32]' --range -3 2 --iterations 3 --atol 0 --rtol 0 --autotune-mode exhaustive --threshold 0 --max-combinations 4 --report target/plugins-demo/report.json -o target/plugins-demo/best.onnx --json
moon run cmd/moontensorcheck -- run target/plugins-demo/activations.onnx target/plugins-demo/best.onnx --dim batch 13 --iterations 3 --range -4 1 --atol 0 --rtol 0 --json
```

The report covers four choices including the original graph. Check `trials` for output names, validation errors and measured latencies. The last command checks the saved winner at a different batch size. `selected_config` is a reusable JSON replacement list. It can be empty when no validated candidate improves the original. Timing noise can change the winner on a small graph.

- Default `greedy` tries one more occurrence at a time. `exhaustive` searches subsets lazily, up to `--max-combinations` (default 1000, including baseline). A fractional `--threshold` of 0.1 stops exhaustive search above a 10% latency reduction. Zero disables early exit.
- Use representative data via `--load-inputs` in place of generation options. Every trial checks finite values, names, types, shapes and tolerances on identical inputs before and after timing. The median of 11 timed passes follows 3 warm-ups by default. Each pass averages reported backend inference times over the inputs. Compilation and comparison are excluded.
- For [TensorRT](TENSORRT.md#english), replace `--onnxrt --optimization disabled` with `--trt` and specify profiles if needed. `--plugin-libraries` loads trusted shared libraries. Register [TensorRT Python plugins](PYTHON_PLUGINS.md#english) with `--python-plugins FILE.py... --allow-python`. `--timing-cache FILE` reads an existing cache or creates a new one. `--no-timing-cache` disables reuse across builds. Use distinct output filenames. `--skip-autotuning --save-config-yaml FILE` only exports matches.

### Write a rule or reuse a Polygraphy hook

In `DIR/NAME/pattern.json`, define `name`, replacement `op`, optional custom `domain` and `opset`, external `inputs` and `outputs`, and topologically ordered `nodes`. Every node must contribute to the final node. Reuse a symbolic port name to require the same tensor. Declare initializer symbols in `constants`. Node `attributes` constrain a match. Top-level `attributes` set replacement values. `copy_attributes` reads an attribute by zero-based node position. The matcher skips regions with hidden consumers, including references from nested graphs. Replacement rejects overlaps and stale boundaries.

Native rules and the generated JSON and YAML documents need no interpreter. For block-style YAML from Polygraphy install PyYAML. To use a trusted [pattern.py](../examples/plugins/hooks/Leaky/pattern.py), select `--plugin-dir examples/plugins/hooks --allow-python` with ONNX and GraphSurgeon installed. `MTC_PYTHON` selects the interpreter. A hook can execute arbitrary code. It can supply `get_plugin_metadata`, `get_matching_subgraphs` and an optional `replace_with_plugin`. The native TensorRT builder accepts compiled shared libraries. Python TensorRT plugin registration is a separate mechanism.

## 简体中文

### 去掉多余复制并核对输出

先准备 [CPU 依赖](../tests/backends/requirements.txt) 和 [ONNX Runtime](BACKENDS.md#简体中文)，从仓库根目录运行，输出目录需尚未创建。假设推理工程师想精简模型中的两段 `Identity → LeakyRelu`。中间值 `h` 和最终值 `y` 都对外输出。[示例规则](../examples/plugins/rules/Leaky/pattern.json)去掉两处复制并分别保留各自的负半轴斜率。

```sh
python examples/plugins/generate.py target/plugins-demo
moon run cmd/moontensorcheck -- plugin list target/plugins-demo/activations.onnx --plugin-dir examples/plugins/rules --json
moon run cmd/moontensorcheck -- plugin match target/plugins-demo/activations.onnx --plugin-dir examples/plugins/rules -o target/plugins-demo/matches.yaml
moon run cmd/moontensorcheck -- plugin replace target/plugins-demo/activations.onnx --config target/plugins-demo/matches.yaml --verify -o target/plugins-demo/edited.onnx
moon run cmd/moontensorcheck -- run target/plugins-demo/activations.onnx target/plugins-demo/edited.onnx --dim batch 8 --iterations 3 --range -3 2 --atol 0 --rtol 0 --json
```

预期找到两处匹配，`matches.yaml` 中的斜率分别为 0.25 和 0.125。`--verify` 检查 ONNX Runtime 能否载入新图。最后的 `run` 使用三组含正负数的输入核对数值，预期全部精确匹配。可以用 `--include NAME...` 或 `--exclude NAME...` 按目录名筛选插件。

### 逐个位置测量收益

```sh
moon run cmd/moontensorcheck -- plugin autotune target/plugins-demo/activations.onnx --load-config-yaml target/plugins-demo/matches.yaml --onnxrt --optimization disabled --input-shapes 'x:[8,32]' --range -3 2 --iterations 3 --atol 0 --rtol 0 --autotune-mode exhaustive --threshold 0 --max-combinations 4 --report target/plugins-demo/report.json -o target/plugins-demo/best.onnx --json
moon run cmd/moontensorcheck -- run target/plugins-demo/activations.onnx target/plugins-demo/best.onnx --dim batch 13 --iterations 3 --range -4 1 --atol 0 --rtol 0 --json
```

报告包含原图在内的四种组合。`trials` 记录各次尝试的输出名称、校验错误和耗时。最后一条命令换一个批大小复测保存的模型。可将 `selected_config` 单独保存为 JSON 供 `replace` 重放。如果没有正确且更快的候选，选中列表为空，保留原图。小模型的测量噪声可能影响选择。

- 默认 `greedy` 每次多试一个位置。`exhaustive` 按需枚举子集。`--max-combinations` 默认最多测 1000 种，包含原图。`--threshold 0.1` 表示耗时降低超过 10% 后结束穷举，设为 0 关闭提前结束。
- 可用 `--load-inputs` 替代生成参数，回放代表性样本。计时前后都用相同输入检查输出是否有限、名称、类型、形状和误差。默认预热 3 次，随后测 11 轮，每轮取各样本的后端推理平均耗时，最后取各轮的中位数。编译与比对耗时另计。
- 使用 [TensorRT](TENSORRT.md#简体中文) 时把 `--onnxrt --optimization disabled` 换成 `--trt`，按需指定形状范围。`--plugin-libraries` 加载受信任的共享库。用 `--python-plugins FILE.py... --allow-python` 注册 [TensorRT Python 插件](PYTHON_PLUGINS.md#简体中文)。`--timing-cache FILE` 读取已有缓存或新建文件。`--no-timing-cache` 关闭构建间的缓存复用。请使用新的输出文件名。`--skip-autotuning --save-config-yaml FILE` 仅导出匹配。

### 编写规则或复用 Polygraphy 脚本

在 `DIR/NAME/pattern.json` 中写入 `name`、替换算子 `op`、可选的自定义 `domain` 和 `opset`、边界 `inputs` 和 `outputs`、按拓扑顺序排列的 `nodes`。各节点都要通向最后一个节点。复用同一个符号表示必须连接同一张量。用 `constants` 声明初始化器。节点内的 `attributes` 限制匹配条件，顶层 `attributes` 指定替换属性。`copy_attributes` 按从零开始的节点序号复制属性。若外部节点或嵌套子图还在读取内部值，匹配会跳过该区域。替换时会拒绝重叠区域与失效边界。

原生规则及本工具导出的 JSON、YAML 无需解释器。读取 Polygraphy 缩进式 YAML 需安装 PyYAML。要执行可信的 [pattern.py](../examples/plugins/hooks/Leaky/pattern.py)，需安装 ONNX 与 GraphSurgeon，并显式指定 `--plugin-dir examples/plugins/hooks --allow-python`。`MTC_PYTHON` 可选解释器。脚本能执行任意代码，可提供 `get_plugin_metadata`、`get_matching_subgraphs` 和可选的 `replace_with_plugin`。原生 TensorRT 构建器支持已编译的共享库，暂未接入 TensorRT 的 Python 插件注册机制。

# Repeating checks and reducing ONNX failures

[English](#english) · [简体中文](#简体中文)

## English

Use [TensorRT debugging](ENGINE_DEBUG.md#english) to isolate intermittent builds or find which layers to run in higher precision.

Use `debug repeat` for intermittent failures and `debug reduce` to find a smaller model that triggers a reproducible problem. The [MoonBit package](../tools/debug) runs a command directly or accepts `p` and `f` with `--interactive`. Place `--check` last. All following arguments, including `--help`, go to the child. Only run checks you trust.

### Reproduce and resume a failure

Run these examples from the repository root with fresh output paths. The numeric example needs the [CPU environment](BACKENDS.md#english). The repeat example needs only a Python interpreter.

```sh
python examples/onnxrt/generate.py target/debug-demo
moon run cmd/moontensorcheck -- debug repeat --until bad --max-iterations 4 --save-debug-replay target/debug-demo/repeat.json --check python -c 'import sys; sys.exit(int(sys.argv[1]) == 2)' '{iteration}'
moon run cmd/moontensorcheck -- debug repeat --until 4 --load-debug-replay target/debug-demo/repeat.json --check python -c 'import sys; sys.exit(int(sys.argv[1]) == 2)' '{iteration}'
```

The first run stops at iteration 2 with two passes and one failure. The second replays three decisions and executes iteration 3. A completed search returns 0 even when the check failed. Inspect `failed` or `steps` with `--json`. Invalid arguments, an exhausted limit and an unconfirmed reduction return 2.

By default a nonzero exit code fails the check. `--fail-regex` alone matches any listed expression in stdout or stderr. With `--fail-code`, both code and expression must match. `--ignore-fail-code` takes precedence over expressions and cannot be combined with `--fail-code`. A timeout uses code 124. The child's output goes to stderr on failure unless hidden.

### Isolate a numeric bug

```sh
moon run cmd/moontensorcheck -- debug reduce target/debug-demo/changed.onnx -o target/debug-demo/bad.onnx --min-good target/debug-demo/good.onnx --iter-artifact target/debug-demo/trial.onnx --fail-code 17 --fail-regex 'Unexpected nonzero' --save-debug-replay target/debug-demo/search.json --check python examples/debug/check_bias.py '{model}'
moon run cmd/moontensorcheck -- inspect model target/debug-demo/bad.onnx --graph
moon run cmd/moontensorcheck -- inspect model target/debug-demo/good.onnx --graph
```

The [check](../examples/debug/check_bias.py) feeds float32 zeros and returns 17 for a nonzero output. The failing `Add` adds 0.125. The passing `Relu` preserves zero. Matching a specific symptom avoids treating an unrelated error such as an invalid model as the target failure. Adapt the input generator and oracle to your model, especially when a cut exposes new input tensors.

Bisection assumes a monotonic failure along each boundary. `--mode linear` tries every position on each pass. Neither strategy guarantees a globally minimal subgraph. The reducer moves outputs first and then inputs, retaining edges that cross each cut. Use `--no-reduce-inputs` or `--no-reduce-outputs` to fix a boundary. Annotated graphs work with `--no-shape-inference`. For missing port metadata, use the default ONNX Runtime probe or [static ONNX inference](GRAPH.md#infer-shapes-with-onnx) with `--no-onnxruntime-shape-inference`. The tool executes final checks again, even after replay. `--min-good` only writes a model if a passing candidate was found and rechecked.

### Checkpoint and artifact rules

- A standalone `{iteration}` or `{model}` argument is substituted literally. Environment variables `MTC_ITERATION` and, for model checks, `MTC_MODEL` expose the same values. `--iter-info FILE` supplies a temporary JSON file.
- `--artifacts FILE... --art-dir DIR` moves newly generated files or directories to `good` and `bad` with iteration suffixes. Use unused paths for temporary files, outputs and replay destinations.
- `--save-debug-replay FILE` writes Polygraphy `IterationContext` records. The sibling `_skip_current` checkpoint treats the in-progress check as failed if the process is interrupted. Use `--load-debug-replay` only with the same model, command, search mode and environment. Use a different path to save a resumed run. Native reduction records include a change detector. Upstream records may only carry a node count, and branched graphs can visit different candidates.

## 简体中文

排查偶发的构建问题或定位需要更高精度的层，见 [TensorRT 调试](ENGINE_DEBUG.md#简体中文)。

用 `debug repeat` 复现偶发错误，用 `debug reduce` 把稳定复现的 ONNX 故障缩小到子图。[MoonBit 接口](../tools/debug)可以直接执行检查命令，也可以用 `--interactive` 输入 `p` 或 `f` 判定。请把 `--check` 放在最后，其后的所有参数都会原样传给子进程，包括 `--help`。只运行可信的检查程序。

### 复现并接着执行

在仓库根目录运行下面的示例，使用尚未占用的输出路径。数值检查需配置 [CPU 环境](BACKENDS.md#简体中文)。重复执行示例只用到 Python 解释器。

```sh
python examples/onnxrt/generate.py target/debug-demo
moon run cmd/moontensorcheck -- debug repeat --until bad --max-iterations 4 --save-debug-replay target/debug-demo/repeat.json --check python -c 'import sys; sys.exit(int(sys.argv[1]) == 2)' '{iteration}'
moon run cmd/moontensorcheck -- debug repeat --until 4 --load-debug-replay target/debug-demo/repeat.json --check python -c 'import sys; sys.exit(int(sys.argv[1]) == 2)' '{iteration}'
```

首次运行通过两次，第 2 号迭代失败后停止。第二次复用已有的三条记录，只执行第 3 号迭代。搜索正常完成返回 0，即使检查发现失败。加 `--json` 查看 `failed` 和 `steps`。参数出错、迭代耗尽或缩减结果复验不通过时返回 2。

默认按非零退出码判定失败。单用 `--fail-regex` 时，标准输出和错误输出中匹配任一表达式即失败。加上 `--fail-code` 后需要同时命中退出码和表达式。`--ignore-fail-code` 优先于表达式，不能与 `--fail-code` 同用。超时按退出码 124 处理。失败时默认把子进程输出写到标准错误。

### 定位数值错误

```sh
moon run cmd/moontensorcheck -- debug reduce target/debug-demo/changed.onnx -o target/debug-demo/bad.onnx --min-good target/debug-demo/good.onnx --iter-artifact target/debug-demo/trial.onnx --fail-code 17 --fail-regex 'Unexpected nonzero' --save-debug-replay target/debug-demo/search.json --check python examples/debug/check_bias.py '{model}'
moon run cmd/moontensorcheck -- inspect model target/debug-demo/bad.onnx --graph
moon run cmd/moontensorcheck -- inspect model target/debug-demo/good.onnx --graph
```

[检查脚本](../examples/debug/check_bias.py)输入全零的 float32 张量，发现非零输出时返回 17。失败子图只剩一个加上 0.125 的 `Add`，通过的子图只剩一个保持零值的 `Relu`。限定报错文本和返回码可避免把模型无效等无关错误当成目标故障。切分模型会暴露中间输入，请按业务调整输入生成和判定逻辑。

二分搜索假设移动边界时故障判定呈单调变化。`--mode linear` 逐一尝试每个边界位置。两种方法都不保证得到全局最小子图。工具先缩输出再缩输入，保留所有跨边界的依赖。用 `--no-reduce-inputs` 或 `--no-reduce-outputs` 固定一侧。标注齐全的模型可用 `--no-shape-inference`。缺少端口信息时，默认用 ONNX Runtime 补全，也可以用 `--no-onnxruntime-shape-inference` 改用 [ONNX 静态推断](GRAPH.md#用-onnx-静态推断形状)。即使使用回放，工具也会重新执行最终检查。只有找到并复验通过的模型才会写入 `--min-good`。

### 检查点和产物

- 独立参数 `{iteration}` 和 `{model}` 会被直接替换。子进程也可读取 `MTC_ITERATION` 和缩减时的 `MTC_MODEL`。`--iter-info FILE` 提供本轮临时 JSON。
- `--artifacts FILE... --art-dir DIR` 把新生成的文件或目录按结果移入 `good` 或 `bad`，并在名称中加入迭代编号。临时文件、最终产物和新回放记录都应使用未占用的路径。
- `--save-debug-replay FILE` 写入 Polygraphy 的 `IterationContext` 记录。带 `_skip_current` 后缀的检查点把中断时的本轮视为失败。只有模型、命令、模式和环境保持一致时才应使用 `--load-debug-replay`，续跑时另选新路径保存。本工具生成的缩减记录可检测候选模型的变动。上游文件可能只有节点数，分支图的搜索路径也可能不同。

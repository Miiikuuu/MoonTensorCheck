# Debugging TensorRT builds

[English](#english) · [简体中文](#简体中文)

## English

Use the [optional TensorRT module](TENSORRT.md#english) and [CPU runner](BACKENDS.md#english). Start at the repository root with fresh output paths. The [example](../examples/debug/precision.py) adds two 16 × 16 matrices and applies ReLU. Both tools run a trusted check command on each temporary engine. Put `--check` last.

### Collect builds and tactics

```sh
moon build --release
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
python examples/debug/precision.py target/engine-debug/add.onnx
"$cli" debug build target/engine-debug/add.onnx --until 2 --save-tactics choices.json --artifacts trial.engine choices.json --iter-artifact trial.engine --art-dir target/engine-debug/logs --json --check "$cli" run target/engine-debug/add.onnx '{model}' --atol 0 --rtol 0
```

The command builds two fresh plans and sorts engines and tactic records by verdict. Both should pass. For an intermittent failure, use `--until bad --max-iterations 20`. Compare two populated buckets with `inspect diff-tactics --dir target/engine-debug/logs`. Use `-o FILE` to keep the last build, even if its check failed. Replays are disabled for `debug build`. A builder error stops the run before the check. TensorRT 10.16 can reject tactic recording at optimization level 0.

### Restore precision

```sh
"$cli" debug precision target/engine-debug/add.onnx --fp16 --layer-precisions add:float16 --builder-optimization-level 0 --save-debug-replay target/engine-debug/search.json -o target/engine-debug/verified.engine --hide-fail-output --json --check "$cli" run target/engine-debug/add.onnx '{model}' --atol 0 --rtol 0
"$cli" run target/engine-debug/add.onnx target/engine-debug/verified.engine --atol 0 --rtol 0 --json
```

Forcing FP16 addition introduces rounding. On the tested RTX 4060, the search reports `["add"]` and a fresh engine passes at zero tolerance. Results depend on the SDK and device. The search checks the baseline, then a prefix of eligible execution layers. Constants and non-activation outputs are excluded. `--direction reverse` selects a suffix. Bisection assumes monotonic improvement. Use `--mode linear` to try each length in sequence. `--precision float16` requires `--fp16`.

A precision replay records the candidate layers and a change detector for the model and settings. Reuse it only with the same command, environment and inputs. A final fresh build and check are mandatory even with `--load-debug-replay`. No passing configuration or a failed recheck returns 2 without writing the result. See [command matching and checkpoints](DEBUG.md#checkpoint-and-artifact-rules).

## 简体中文

先配置 [TensorRT 模块](TENSORRT.md#简体中文)与 [CPU 运行器](BACKENDS.md#简体中文)。在仓库根目录使用新的输出路径。[示例](../examples/debug/precision.py)把两个 16 × 16 矩阵相加后执行 ReLU。两条命令每轮都会把引擎交给指定的检查程序，请使用可信程序并把 `--check` 放在最后。

### 归档引擎与策略

```sh
moon build --release
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
python examples/debug/precision.py target/engine-debug/add.onnx
"$cli" debug build target/engine-debug/add.onnx --until 2 --save-tactics choices.json --artifacts trial.engine choices.json --iter-artifact trial.engine --art-dir target/engine-debug/logs --json --check "$cli" run target/engine-debug/add.onnx '{model}' --atol 0 --rtol 0
```

连续构建两次，每轮按检查结果存放引擎和策略文件。示例应当两次都通过。排查偶发问题时可用 `--until bad --max-iterations 20`，两个目录都有记录后执行 `inspect diff-tactics --dir target/engine-debug/logs`。加 `-o FILE` 可保留最后一次构建，即使检查未通过。`debug build` 禁用回放，遇到构建错误立即停止。TensorRT 10.16 在优化等级 0 下记录策略可能失败。

### 定位精度损失

```sh
"$cli" debug precision target/engine-debug/add.onnx --fp16 --layer-precisions add:float16 --builder-optimization-level 0 --save-debug-replay target/engine-debug/search.json -o target/engine-debug/verified.engine --hide-fail-output --json --check "$cli" run target/engine-debug/add.onnx '{model}' --atol 0 --rtol 0
"$cli" run target/engine-debug/add.onnx target/engine-debug/verified.engine --atol 0 --rtol 0 --json
```

强制使用 FP16 做加法会引入舍入误差。实测 RTX 4060 上搜索结果是 `["add"]`，重新构建后通过零容差检查。其他设备或 SDK 上的结果可能不同。搜索从原始配置开始，逐步提高靠近输入端的计算层精度，排除常量及非激活值输出。`--direction reverse` 从输出端开始。二分法假定增加高精度层后结果单调改善，`--mode linear` 可依次尝试每种长度。`--precision float16` 需要同时开启 `--fp16`。

精度回放记录候选层和模型、配置的变动标识。请在输入、命令和环境不变时复用。即使指定 `--load-debug-replay`，最终方案也要重新构建并检查。没有方案通过或复验失败时返回 2，不写出最终引擎。详见[检查点和产物](DEBUG.md#检查点和产物)。

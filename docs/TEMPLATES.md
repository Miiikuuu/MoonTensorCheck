# Editable Python templates

[English](#english) · [简体中文](#简体中文)

## English

The [template package](../tools/template) generates Python source on a machine without the target SDK. It creates new files and leaves execution to the caller. Inspect the code before running it. Only load plugins you trust. Relative paths resolve from the directory where you run Python.

### Edit an ONNX graph

Run these commands from the repository root in the [CPU test environment](../tests/backends/requirements.txt). To change the graph, edit `transform(graph)` in `edit.py` before running it. The unmodified script infers shapes, folds constants, removes unused nodes and validates the result before saving `foldable_updated.onnx`. Set `--save-model` to choose a different file.

```sh
python examples/onnxrt/generate.py target/templates-demo
moon run cmd/moontensorcheck -- template onnx-gs target/templates-demo/foldable.onnx --shape-inference --fold-constants --cleanup -o target/templates-demo/edit.py
python target/templates-demo/edit.py
moon run cmd/moontensorcheck -- check lint target/templates-demo/foldable_updated.onnx --static --json
```

### Generate TensorRT loaders

Continue in the same directory. The generated loaders use the TensorRT Python API and accept the same entry points as Polygraphy's network and config scripts.

```sh
moon run cmd/moontensorcheck -- template trt-network target/templates-demo/baseline.onnx -o target/templates-demo/network.py
moon run cmd/moontensorcheck -- template trt-config --input-shapes 'x:[4,2]' --fp16 --memory-pool-limit workspace:128M -o target/templates-demo/config.py
```

On a [TensorRT 10 host](TENSORRT.md), import both modules. Call `builder, model, parser = network.load_network()` and then `cfg = config.load_config(builder, model)`. Keep the parser alive until `builder.build_serialized_network(model, cfg)` returns. Omitting the model when generating the network gives an empty network and a two-item return value. Edit `modify_network` to add layers.

For INT8, supply `--int8 --calibration-cache FILE` with an existing entropy-v2 cache or implement the calibrator in the generated file. Use the native [calibration workflow](CALIBRATION.md) to collect new batches. The [GPU tests](../tests/accelerators/test_template_trt.py) build engines with both the SDK and Polygraphy and compare their outputs. [Sharding hints](SHARD.md) use a JSON template.

### Replay a run command

Use `run --gen-script FILE` (alias `--gen`) to save the command without opening the model, loading plugins, or running inference. Use `-` to print the Python source. The generator checks options and runner selection. File contents, runtime dependencies and model-specific settings are checked when the script runs.

The script uses the Python standard library and calls the native MoonTensorCheck CLI. Set `MTC_CLI` to its absolute path or put `moontensorcheck` on `PATH`. After `moon build --release`, the Linux binary is `_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe`. Use the directory created above and run from the repository root.

```sh
moon run cmd/moontensorcheck -- run --load-outputs examples/runs/three.json --pair 0 1 --validate --compare simple l2 --atol 0.3 --l2-threshold 0.3 --json --gen-script target/templates-demo/replay.py
python target/templates-demo/replay.py
```

The three samples pass. Change the L2 limit in `SETTINGS["arguments"]` from 0.3 to 0.2 and rerun to see iteration 1 fail. Use `command()` to inspect the argument list or `run(capture_output=True)` to get a Python `CompletedProcess`. Exit codes are 0 for a pass, 1 for a failed check and 2 for an input or startup error. Importing the script only defines these functions.

Each argument stays a separate string. Review private paths and values before sharing. The script embeds no model files, credentials from the environment or runtime libraries. Supply those dependencies and use fresh output paths when replaying a capture.

## 简体中文

[模板包](../tools/template)可以在未安装目标 SDK 的机器上生成 Python 源码。命令只创建新文件，执行前请先查看脚本。插件只应来自可信来源。相对路径从运行 Python 的工作目录解析。

### 编辑 ONNX 计算图

在[CPU 测试环境](../tests/backends/requirements.txt)中从仓库根目录运行以下命令。需要改图时，先编辑 `edit.py` 中的 `transform(graph)`。原样执行会推断形状、折叠常量、清理无用节点并检查模型，保存为 `foldable_updated.onnx`。可以用 `--save-model` 指定其他文件名。

```sh
python examples/onnxrt/generate.py target/templates-demo
moon run cmd/moontensorcheck -- template onnx-gs target/templates-demo/foldable.onnx --shape-inference --fold-constants --cleanup -o target/templates-demo/edit.py
python target/templates-demo/edit.py
moon run cmd/moontensorcheck -- check lint target/templates-demo/foldable_updated.onnx --static --json
```

### 生成 TensorRT 加载脚本

在同一目录继续。生成的脚本直接调用 TensorRT Python API，入口函数与 Polygraphy 的网络和配置脚本兼容。

```sh
moon run cmd/moontensorcheck -- template trt-network target/templates-demo/baseline.onnx -o target/templates-demo/network.py
moon run cmd/moontensorcheck -- template trt-config --input-shapes 'x:[4,2]' --fp16 --memory-pool-limit workspace:128M -o target/templates-demo/config.py
```

在 [TensorRT 10 环境](TENSORRT.md)中导入两个模块，先调用 `builder, model, parser = network.load_network()`，再调用 `cfg = config.load_config(builder, model)`。请让解析器存活到 `builder.build_serialized_network(model, cfg)` 返回。生成网络脚本时省略输入模型，加载器将返回构建器和空网络。可以在 `modify_network` 中添加网络层。

使用 INT8 时，可通过 `--int8 --calibration-cache FILE` 读取现有的 EntropyCalibrator2 缓存，也可以自行实现校准器。采集新批次请使用[原生校准流程](CALIBRATION.md)。[GPU 测试](../tests/accelerators/test_template_trt.py)分别用 SDK 和 Polygraphy 构建引擎并对照推理输出。[分片配置](SHARD.md)使用 JSON 模板。

### 回放运行命令

`run --gen-script FILE`（别名 `--gen`）保存可复现的命令，生成时不打开模型、不加载插件、不执行推理。用 `-` 可以把 Python 源码打印到标准输出。生成时检查参数和运行器组合，执行时再检查文件内容、运行库及模型相关设置。

脚本使用 Python 标准库调用原生 MoonTensorCheck CLI。将 `MTC_CLI` 设为可执行文件的绝对路径，或将 `moontensorcheck` 放到 `PATH`。在 Linux 上运行 `moon build --release` 后，可执行文件为 `_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe`。使用上文创建的目录，从仓库根目录运行以下命令。

```sh
moon run cmd/moontensorcheck -- run --load-outputs examples/runs/three.json --pair 0 1 --validate --compare simple l2 --atol 0.3 --l2-threshold 0.3 --json --gen-script target/templates-demo/replay.py
python target/templates-demo/replay.py
```

三轮样本都会通过。把 `SETTINGS["arguments"]` 中的 L2 阈值从 0.3 改为 0.2，再运行就会看到第 1 轮失败（从 0 开始编号）。使用 `command()` 可以查看参数列表，使用 `run(capture_output=True)` 可以取得 Python 的 `CompletedProcess`。退出码 0 表示通过，1 表示检查失败，2 表示输入或启动错误。导入脚本不会自动运行。

每个参数都保留为独立字符串。分享前请检查其中的私有路径和参数值。脚本不会嵌入模型、来自环境变量的凭据或运行库。回放时请准备好相关依赖，保存数据时请使用新路径。

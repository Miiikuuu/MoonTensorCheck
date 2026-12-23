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

# TensorRT Python plugins

[English](#english) · [简体中文](#简体中文)

## English

### Register a device operator

A plugin author can replace a subgraph, build a TensorRT engine with a Python implementation, and compare its results against the original ONNX model. Use the [native TensorRT module](TENSORRT.md#english), ONNX Runtime and the matching [Python packages](../tests/accelerators/requirements.txt) in an active environment. The example uses the experimental `tensorrt.plugin` API in TensorRT 10.16.1.11 and CUDA 13. Run it on Linux with a compatible GPU from the repository root.

Build the optional extension for the interpreter that will run the plugin. The tested Python 3.13 environment pins pybind11 3.0.1 to match the SDK's callback interface. Keep the extension next to the shared library so the worker can find it. The default CMake build leaves the extension disabled.

```bash
python -m pip install -r tests/accelerators/requirements.txt
cmake -S backend/trt/native -B target/trt -DCMAKE_BUILD_TYPE=Release \
  -DMTC_TRT_PYTHON_PLUGINS=ON -DPython_EXECUTABLE="$(command -v python)"
cmake --build target/trt --parallel 1
export MTC_TRT_BRIDGE="$PWD/target/trt/libmtc_trt.so"
```

Review the [device copy](../examples/plugins/qdp/copy_plugin.py) first. `--allow-python` authorizes the named modules and any selected `pattern.py` hooks to execute with your account privileges. Pass only trusted local files. The worker is a separate process, with a private interpreter and CUDA context. It has access to your files. No registration script is taken from model metadata or YAML.

```sh
export MTC_TRT_PYTHON="$(command -v python)"
python examples/plugins/generate.py target/qdp-demo
moon run cmd/moontensorcheck -- plugin match target/qdp-demo/activations.onnx --plugin-dir examples/plugins/qdp/patterns -o target/qdp-demo/matches.yaml --json
moon run cmd/moontensorcheck -- plugin replace target/qdp-demo/activations.onnx --config target/qdp-demo/matches.yaml -o target/qdp-demo/copy.onnx --json
```

The [rule](../examples/plugins/qdp/patterns/Copy/pattern.json) replaces both Identity nodes with `Copy` nodes in namespace `mtc`, version `1`. Each checks the `precision` string attribute at build time and again after loading the engine, then copies an FP32 tensor on the stream supplied by TensorRT. The plugin strips trailing NUL bytes from ONNX string fields. The graph retains two LeakyRelu stages. The original model remains the ONNX Runtime reference.

### Build and compare

```sh
moon run cmd/moontensorcheck -- convert target/qdp-demo/copy.onnx -o target/qdp-demo/native.engine --trt-min-shapes 'x:[1,32]' --trt-opt-shapes 'x:[4,32]' --trt-max-shapes 'x:[8,32]' --save-timing-cache target/qdp-demo/timing.cache --allow-python --python-plugins examples/plugins/qdp/copy_plugin.py --json
moon run cmd/moontensorcheck -- run target/qdp-demo/activations.onnx target/qdp-demo/native.engine --input-shapes 'x:[4,32]' --iterations 3 --range -2 2 --atol 0 --rtol 0 --allow-python --python-plugins examples/plugins/qdp/copy_plugin.py --json
moon run examples/plugins/qdp -- --allow-python
```

The CLI checks three batches of shape [4, 32] with zero tolerance on both outputs. The [MoonBit example](../examples/plugins/qdp/main.mbt) reads the graph into memory, builds a separate profile, runs a large and a small batch, and verifies every output value after closing the packed session. Negative inputs are multiplied by 1/4 for `h` and 1/32 for `y`.

Pass the same `--python-plugins FILE.py... --allow-python` options whenever parsing, building, inspecting or loading a plan that needs a Python creator. The process imports files in argument order. Filenames must resolve to distinct Python files. `MTC_TRT_PYTHON` selects the executable, with `MTC_PYTHON` and then `python` as fallbacks. Each build and active engine owns its registry. Native-only TensorRT requests need no interpreter. The plugin process uses the same C++ builder, timing cache and profile checks as the native backend. Device tensors of at least 256 KiB move directly between CUDA and packed arrays. Small tensors use batched transfers to avoid synchronizing the stream for each port. When available, the CUDA bindings register up to 4 MiB per direction in the existing shared mapping. Ordinary host transfers remain available without registration. Set `MTC_WORKER_SHM=0` to exercise the socket path. See the [measurements](../benchmarks/README.md#tensorrt-python-plugins).

### Measure candidate replacements

```sh
moon run cmd/moontensorcheck -- plugin autotune target/qdp-demo/activations.onnx --load-config-yaml target/qdp-demo/matches.yaml --timing-cache target/qdp-demo/timing.cache --input-shapes 'x:[4,32]' --iterations 2 --range -2 2 --autotune-mode exhaustive --threshold 0 --atol 0 --rtol 0 --allow-python --python-plugins examples/plugins/qdp/copy_plugin.py -o target/qdp-demo/tuned.onnx --json
```

The search checks all four subsets including the original network. Verify `matches.Copy` is 2 and inspect `trials`. A candidate must preserve the outputs before and after timing. A device copy may cost more than the Identity it replaces, so the optimal result can be the original graph. The reported latency excludes build time, registration and communication between the processes. Use `--plugin-libraries` for native libraries in autotuning. The [GPU tests](../tests/accelerators/test_python_plugins.py) load engines in both directions with Polygraphy and test missing trust, import errors and output ownership.

## 简体中文

### 注册设备算子

插件作者可以将子图替换为自定义算子，用 Python 实现构建 TensorRT 引擎，再用原始 ONNX 模型核对数值。请先准备 [TensorRT 原生模块](TENSORRT.md#简体中文)、ONNX Runtime 和对应的 [Python 依赖](../tests/accelerators/requirements.txt)。示例使用 TensorRT 10.16.1.11 的实验性 `tensorrt.plugin` 接口和 CUDA 13。请在具备兼容 GPU 的 Linux 主机上，从仓库根目录执行。

请使用运行插件的 Python 解释器构建可选扩展。实测环境为 Python 3.13，固定使用 pybind11 3.0.1 以匹配 SDK 的回调接口。工作进程在共享库旁边查找扩展。CMake 默认关闭此功能。

```bash
python -m pip install -r tests/accelerators/requirements.txt
cmake -S backend/trt/native -B target/trt -DCMAKE_BUILD_TYPE=Release \
  -DMTC_TRT_PYTHON_PLUGINS=ON -DPython_EXECUTABLE="$(command -v python)"
cmake --build target/trt --parallel 1
export MTC_TRT_BRIDGE="$PWD/target/trt/libmtc_trt.so"
```

先检查[设备复制脚本](../examples/plugins/qdp/copy_plugin.py)。`--allow-python` 授权列出的模块和选中的 `pattern.py` 钩子以当前账号权限运行。工作进程有独立的解释器和 CUDA 上下文，也可以访问本机文件。请仅使用可信代码。模型元数据和 YAML 不会指定需要导入的脚本。

```sh
export MTC_TRT_PYTHON="$(command -v python)"
python examples/plugins/generate.py target/qdp-demo
moon run cmd/moontensorcheck -- plugin match target/qdp-demo/activations.onnx --plugin-dir examples/plugins/qdp/patterns -o target/qdp-demo/matches.yaml --json
moon run cmd/moontensorcheck -- plugin replace target/qdp-demo/activations.onnx --config target/qdp-demo/matches.yaml -o target/qdp-demo/copy.onnx --json
```

[匹配规则](../examples/plugins/qdp/patterns/Copy/pattern.json)把两个 Identity 都替换成命名空间为 `mtc`、版本为 `1` 的 `Copy` 节点。每个节点在构建和加载后都检查 `precision` 字符串属性，去掉 ONNX 字符串字段末尾的空字符，再在 TensorRT 指定的流上复制一个 FP32 张量。两层 LeakyRelu 保持不变。ONNX Runtime 继续运行原始模型。

### 构建和比较

```sh
moon run cmd/moontensorcheck -- convert target/qdp-demo/copy.onnx -o target/qdp-demo/native.engine --trt-min-shapes 'x:[1,32]' --trt-opt-shapes 'x:[4,32]' --trt-max-shapes 'x:[8,32]' --save-timing-cache target/qdp-demo/timing.cache --allow-python --python-plugins examples/plugins/qdp/copy_plugin.py --json
moon run cmd/moontensorcheck -- run target/qdp-demo/activations.onnx target/qdp-demo/native.engine --input-shapes 'x:[4,32]' --iterations 3 --range -2 2 --atol 0 --rtol 0 --allow-python --python-plugins examples/plugins/qdp/copy_plugin.py --json
moon run examples/plugins/qdp -- --allow-python
```

命令行用三批形状为 [4, 32] 的输入，按零容差核对两个输出。[MoonBit 示例](../examples/plugins/qdp/main.mbt)从内存构建另一份配置，先处理大批量，再处理小批量。关闭原始字节会话后，逐元素验证两轮输出。负数在 `h` 中乘以 1/4，在 `y` 中乘以 1/32。

解析、构建、检查或加载需要 Python 插件的引擎时，都要传入相同的 `--python-plugins FILE.py... --allow-python`。脚本按参数顺序导入，解析路径后不能指向同一个文件。`MTC_TRT_PYTHON` 指定解释器，未设置时依次使用 `MTC_PYTHON` 和 PATH 中的 `python`。每次构建和激活引擎都使用独立的注册表。仅使用原生 TensorRT 时无需启动解释器。两条路径复用同一个 C++ 构建器、计时缓存和形状检查。推理时，达到 256 KiB 的设备张量在 CUDA 和进程内的连续数组之间直接传输。小张量一起传输，减少逐个同步的开销。在支持 CUDA 绑定时，输入和输出各自最多注册已有共享区中的 4 MiB，也可以使用普通主机内存传输。设置 `MTC_WORKER_SHM=0` 可测试套接字路径。参见[性能数据](../benchmarks/README.md#tensorrt-python-插件)。

### 测试替换方案

```sh
moon run cmd/moontensorcheck -- plugin autotune target/qdp-demo/activations.onnx --load-config-yaml target/qdp-demo/matches.yaml --timing-cache target/qdp-demo/timing.cache --input-shapes 'x:[4,32]' --iterations 2 --range -2 2 --autotune-mode exhaustive --threshold 0 --atol 0 --rtol 0 --allow-python --python-plugins examples/plugins/qdp/copy_plugin.py -o target/qdp-demo/tuned.onnx --json
```

搜索覆盖原图和三种替换组合。检查 `matches.Copy` 是否为 2，再查看 `trials`。每种候选方案都要在计时前后通过数值校验。额外的设备复制可能比原来的 Identity 更慢，因此最终保存的模型可能仍是原图。报告耗时排除构建、注册和进程通信。调优时可使用 `--plugin-libraries` 加载原生共享库。[GPU 测试](../tests/accelerators/test_python_plugins.py)验证和 Polygraphy 双向加载引擎，也覆盖未授权、导入失败和输出生命周期。

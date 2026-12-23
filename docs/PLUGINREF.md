# CPU reference operators

[English](#english) · [简体中文](#简体中文)

## English

Use [PluginRef](../backend/pluginref) to test an ONNX operator against a CPU implementation. The built-in registry covers `Identity`, `InstanceNormalization` and `MeanVarianceNormalization`. Unsupported nodes produce an error with the operator name. Reference execution requires no ONNX Runtime, CUDA or Python.

### Add an operator and compare results

The first command runs a [self-contained MoonBit example](../examples/pluginref/main.mbt). It registers `demo.Leaky`, reads its `alpha` attribute and maps `[-4, 2, 3, -2]` to `[-1, 2, 3, -0.5]`. The remaining commands use the [CPU test environment](../tests/backends/requirements.txt) and [ONNX Runtime setup](BACKENDS.md) to generate and compare a normalization model. Run from the repository root with a fresh output directory.

```sh
moon run examples/pluginref
python examples/plugins/generate.py target/pluginref-demo
moon run cmd/moontensorcheck -- run target/pluginref-demo/normalization.onnx --pluginref --dim batch 3 --iterations 5 --save-inputs target/pluginref-demo/inputs.json --save-outputs target/pluginref-demo/reference.json --polygraphy
moon run cmd/moontensorcheck -- run target/pluginref-demo/normalization.onnx --onnxrt --pluginref --load-inputs target/pluginref-demo/inputs.json --stream --atol 0.000005 --rtol 0.00001 --json
```

The reference run saves five input batches and both outputs in Polygraphy JSON. The last command replays the same data on both backends one sample at a time. Expect `matched` to be 5 with zero mismatches. For one ONNX model, runner names follow the order ONNX Runtime providers, direct TensorRT and PluginRef. Assign one `--name` per runner to change the labels.

Each MoonBit registry is local. Use `registry(defaults=false)` to start empty. Register a callback per domain and operator name and pass the registry to `runner`. Activation binds the callbacks for the session. Missing optional inputs appear as `None`. Return one tensor per node output in declaration order. The runner uses the graph names and releases intermediate tensors at their last use.

Instance normalization requires shape `[N, C, ...]` and a floating-point scale and bias per channel. Mean-variance normalization uses axes `[0, 2, 3]` unless specified. Both follow [Polygraphy's equations](PORTING.md). Parallel reductions and different accumulator precision can change the final bits, especially for nearly constant inputs. Use [tolerances and validation](WORKFLOWS.md) appropriate for the model. See the [CPU benchmark](../benchmarks/README.md#plugin-reference-normalization).

## 简体中文

[PluginRef](../backend/pluginref) 用 CPU 参考实现验证 ONNX 算子。内置 `Identity`、`InstanceNormalization` 和 `MeanVarianceNormalization`，遇到未注册的算子会报告名称。参考执行本身无需 ONNX Runtime、CUDA 或 Python。

### 注册算子并对照输出

第一条命令直接运行[独立 MoonBit 示例](../examples/pluginref/main.mbt)。示例注册 `demo.Leaky`，读取 `alpha` 属性，把 `[-4, 2, 3, -2]` 映射为 `[-1, 2, 3, -0.5]`。后续命令需要 [CPU 测试环境](../tests/backends/requirements.txt)和 [ONNX Runtime](BACKENDS.md)，用于生成归一化模型并对照两个后端。请从仓库根目录运行，输出目录需尚未创建。

```sh
moon run examples/pluginref
python examples/plugins/generate.py target/pluginref-demo
moon run cmd/moontensorcheck -- run target/pluginref-demo/normalization.onnx --pluginref --dim batch 3 --iterations 5 --save-inputs target/pluginref-demo/inputs.json --save-outputs target/pluginref-demo/reference.json --polygraphy
moon run cmd/moontensorcheck -- run target/pluginref-demo/normalization.onnx --onnxrt --pluginref --load-inputs target/pluginref-demo/inputs.json --stream --atol 0.000005 --rtol 0.00001 --json
```

参考运行以 Polygraphy JSON 保存 5 个输入批次和每轮两个输出。最后一条命令让两个后端逐轮重放同一批输入，预期 `matched` 为 5，不匹配轮数为 0。单模型同时指定多个后端时，顺序为各 ONNX Runtime 执行提供程序、原生 TensorRT、PluginRef。可以逐个使用 `--name` 命名。

每个 MoonBit 注册表相互独立。可用 `registry(defaults=false)` 创建空表，按域和算子名注册回调，再把注册表传入 `runner`。激活时绑定本次会话的实现。缺省输入为 `None`，返回的张量按节点输出顺序排列。运行器沿用图中的名称，最后一次读取中间张量后释放引用。

实例归一化要求 `[N, C, ...]` 形状，以及每个通道的浮点缩放值和偏置。均值方差归一化默认使用 `[0, 2, 3]` 轴。两种算法都遵循 [Polygraphy 的公式](PORTING.md)。归约顺序和累加精度可能导致末位差异，输入接近常数时尤其需要关注。请按模型设置[容差与验证](WORKFLOWS.md)，性能见 [CPU 基准](../benchmarks/README.md#插件参考计算)。

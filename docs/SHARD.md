# Shard a model and check both ranks

[English](#english) · [简体中文](#简体中文)

## English

The [MoonBit sharder](../tools/multi_device) reads ONNX and exchanges hints with Polygraphy. Sharding requires no GPU. The generated model contains TensorRT-specific operators such as `DistCollective`. Running it across devices requires a runtime that implements those operators. The [example](../examples/shard/demo.py) uses NumPy and ONNX from [the CPU test environment](../tests/backends/requirements.txt) to simulate two ranks.

### Context parallel attention

From the repository root, create a fresh example directory and generate editable hints. In this model Q and V have shape `[1, sequence_length, 4]`. K is already transposed to `[1, 4, sequence_length]`. The key axis is 2 and the value axis is 1.

```sh
python examples/shard/demo.py generate target/shard-demo
moon run cmd/moontensorcheck -- template shard-hints target/shard-demo/attention.onnx --gpus 2 --nb-rank 2 --k-idx 2 --v-idx 1 -o target/shard-demo/cp.json
moon run cmd/moontensorcheck -- multi-device shard target/shard-demo/attention.onnx --hint target/shard-demo/cp.json -o target/shard-demo/context.onnx
```

Inspect `cp.json` before applying similar hints to another model. The default pattern is MatMul → Softmax → MatMul. Use `--attention-pattern 1` on both commands for the split Q/K scaling pattern. Model boundaries named by the hints use reduce-scatter on input and all-gather on output. K and V are gathered inside the block. The default max reduction assumes identical copies of the input. Static sequence lengths must divide evenly. Choose suitable run-time lengths for symbolic dimensions.

`--cp-type fused` replaces the block with an Attention operation. Check the required layout and apply permutations such as `--k-shuffle 0 2 1`. Use `--is-causal` only for causal attention. The CPU demonstration covers unfused attention.

### Tensor parallel MLP

`--one-shot` generates and applies hints in one command. The output name in TP mode supplies a stem. Both ranks get their own ONNX file and a separate `.data` file for large initializers.

```sh
moon run cmd/moontensorcheck -- multi-device shard target/shard-demo/mlp.onnx --one-shot --parallelism TP --nb-rank 2 --gpus 2 -o target/shard-demo/mlp.onnx --json
python examples/shard/demo.py verify target/shard-demo
```

The gated MLP splits the gate and up projection columns, then the down projection rows. A sum reduction combines the partial outputs. The command prints the paths to `mlp_tp2_rank0.onnx` and `mlp_tp2_rank1.onnx`. Verification compares both ranks with the unmodified attention and MLP for sequence lengths 2, 6 and 18. It exercises the arithmetic on CPU. It does not measure network traffic or verify NCCL execution.

The sharder also recognizes separate or concatenated Q/K/V projections feeding `AttentionPlugin`. Head counts and static cache heads must divide evenly. The [tests](../tests/backends/test_shard.py) compare the graph and weights with Polygraphy and check packed FP4 slicing. Confirm that your projection layouts match these patterns before deploying a new model.

## 简体中文

[MoonBit 切分工具](../tools/multi_device)直接读取 ONNX，可与 Polygraphy 互换提示文件。切图不需要 GPU。生成的模型包含 `DistCollective` 等 TensorRT 专用算子，跨设备运行需要实现这些算子的运行时。[示例](../examples/shard/demo.py)使用 [CPU 测试环境](../tests/backends/requirements.txt)里的 NumPy 和 ONNX 模拟两个分片。

### 注意力的上下文并行

从仓库根目录运行，在新目录中生成模型和可编辑的配置。示例中 Q、V 的形状为 `[1, sequence_length, 4]`，K 已转置为 `[1, 4, sequence_length]`。因此 K 的序列轴是 2，V 的序列轴是 1。

```sh
python examples/shard/demo.py generate target/shard-demo
moon run cmd/moontensorcheck -- template shard-hints target/shard-demo/attention.onnx --gpus 2 --nb-rank 2 --k-idx 2 --v-idx 1 -o target/shard-demo/cp.json
moon run cmd/moontensorcheck -- multi-device shard target/shard-demo/attention.onnx --hint target/shard-demo/cp.json -o target/shard-demo/context.onnx
```

用于其他模型前请检查 `cp.json`。默认识别 MatMul → Softmax → MatMul。若 Q、K 分别缩放，生成配置和切图时均指定 `--attention-pattern 1`。工具在指定的输入上归约并切分，在注意力内部收集 K、V，最后汇集输出。默认取最大值，适合同一输入已复制到每个分片的情况。静态序列长度须能均分，动态维度在运行时也应满足这一条件。

`--cp-type fused` 会用 Attention 替换原计算块。请根据算子的布局要求决定是否加上 `--k-shuffle 0 2 1` 等转置参数。因果注意力可加 `--is-causal`。CPU 示例验证未融合的计算路径。

### 门控 MLP 的张量并行

`--one-shot` 会直接生成并应用配置。TP 模式使用输出路径的文件名前缀，为每个分片分别创建 ONNX 文件，较大权重另存到同名 `.data` 文件。

```sh
moon run cmd/moontensorcheck -- multi-device shard target/shard-demo/mlp.onnx --one-shot --parallelism TP --nb-rank 2 --gpus 2 -o target/shard-demo/mlp.onnx --json
python examples/shard/demo.py verify target/shard-demo
```

工具按列切分门控和上投影矩阵，按行切分下投影矩阵，最后对各分片的局部结果求和。命令会列出 `mlp_tp2_rank0.onnx` 和 `mlp_tp2_rank1.onnx`。验证程序使用长度 2、6 和 18 的序列，把两个分片的结果分别与原始注意力模型和 MLP 对照。此处验证的是 CPU 上的计算逻辑，未测量网络开销或实际 NCCL 通信。

工具还支持向 `AttentionPlugin` 传入独立或拼接的 Q、K、V 投影。注意力头数和缓存中的静态头数都要能均分。[测试](../tests/backends/test_shard.py)会与 Polygraphy 对照图结构和权重，并检查打包的 FP4 切片。部署新模型前请确认投影布局符合这些模式。

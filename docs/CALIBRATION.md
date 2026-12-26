# TensorRT INT8 calibration

[English](#english) · [简体中文](#简体中文)

## English

The [optional TensorRT 10 module](TENSORRT.md#english) uses the SDK's implicit INT8 calibration callbacks. Rebuild the native module for ABI 4. Models with explicit QuantizeLinear or DequantizeLinear operators skip calibration and reject separate calibration options. Use representative data for accuracy evaluation. The synthetic inputs here only exercise cache exchange.

### Build and reuse a cache

Run from the repository root with fresh output paths. The example explicitly sets the matrix multiply layer to INT8. Enabling `--int8` alone lets TensorRT choose higher-precision tactics.

```sh
moon build --release
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
python examples/trt/calibration.py target/int8/sample.onnx
"$cli" inspect model target/int8/sample.onnx --graph --save-input-metadata target/int8/metadata.json
"$cli" data generate target/int8/metadata.json --shape x 4,64 --iterations 4 --seed 7 --stream -o target/int8/batches
"$cli" convert target/int8/sample.onnx -o target/int8/first.engine --int8 --input-shapes 'x:[4,64]' --calibration-data target/int8/batches --calibration-cache target/int8/scales.cache --layer-precisions mm:int8 --precision-constraints obey --json
"$cli" convert target/int8/sample.onnx -o target/int8/cached.engine --int8 --input-shapes 'x:[4,64]' --calibration-cache target/int8/scales.cache --layer-precisions mm:int8 --precision-constraints obey --json
"$cli" run target/int8/first.engine target/int8/cached.engine --load-inputs target/int8/batches --atol 0 --rtol 0 --json
```

Expect `batches=4` and `reused=false` for the first build, then `batches=0` and `reused=true`. The two plans should agree on this example. A match between the two plans checks cache reuse. Also compare each candidate with a full-precision reference on a separate evaluation set to measure quantization error.

### Inputs and constraints

- Supply `--calibration-data FILE_OR_DIR` or reuse `--load-inputs`. Visible JSON, NPY and NPZ files in a directory are read in filename order. NPY uses the name `array`. Without a dataset, generation uses `--seed`, `--iterations` and range options. Use `--calibration-data` on `run` to keep calibration and evaluation feeds separate.
- `convert --int8` accepts a [trusted input script](INPUT_SCRIPTS.md#english) with `--data-loader-script FILE.py[:FUNC]`. Use one input source and a new cache path. When calibration and inference share a script, `run` evaluates it once and reuses the saved samples.
- Execution inputs must match the last optimization profile's optimum dimensions. For shape inputs provide the optimum values. Non-index inputs are packed as FP32. INT32, INT64 and bool are preserved. The [MoonBit feed](../backend/trt/calibration.mbt) retains the packed batches in host memory for the synchronous build. Device buffers are reused between batches.
- The default `IInt8EntropyCalibrator2` is interchangeable with Polygraphy's default. Set `--calibration-base-class` to `IInt8MinMaxCalibrator`, `IInt8EntropyCalibrator` or `IInt8LegacyCalibrator` for other algorithms. Legacy accepts `--quantile` and `--regression-cutoff`, both defaulting to 0.5.
- Keep an existing cache only for the same SDK, algorithm, network, profile and representative data. The CLI validates the header, scale syntax and input names. The cache cannot prove that weights or data stayed the same. Choose a new path to recalibrate. Calibration caches, timing caches and tactic replays have different formats.
- [GPU tests](../tests/accelerators/test_calibration.py) compare the generated cache bytes with Polygraphy, check the actual engine input type of `mm` and compare the outputs of independently built plans. Different tactics can round floating-point reductions differently.

## 简体中文

[TensorRT 10 可选模块](TENSORRT.md#简体中文)通过 SDK 回调实现隐式 INT8 校准。升级后请重新编译 ABI 4 的原生模块。包含 QuantizeLinear 或 DequantizeLinear 的模型会跳过校准，并拒绝另外指定校准参数。评估精度时要使用有代表性的实际输入，这里的合成数据只用于验证缓存交换。

### 构建与复用缓存

在仓库根目录使用未占用的输出路径。本例显式指定矩阵乘法层使用 INT8。仅启用 `--int8` 时，TensorRT 仍可为部分层选择更高精度。

```sh
moon build --release
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
python examples/trt/calibration.py target/int8/sample.onnx
"$cli" inspect model target/int8/sample.onnx --graph --save-input-metadata target/int8/metadata.json
"$cli" data generate target/int8/metadata.json --shape x 4,64 --iterations 4 --seed 7 --stream -o target/int8/batches
"$cli" convert target/int8/sample.onnx -o target/int8/first.engine --int8 --input-shapes 'x:[4,64]' --calibration-data target/int8/batches --calibration-cache target/int8/scales.cache --layer-precisions mm:int8 --precision-constraints obey --json
"$cli" convert target/int8/sample.onnx -o target/int8/cached.engine --int8 --input-shapes 'x:[4,64]' --calibration-cache target/int8/scales.cache --layer-precisions mm:int8 --precision-constraints obey --json
"$cli" run target/int8/first.engine target/int8/cached.engine --load-inputs target/int8/batches --atol 0 --rtol 0 --json
```

首次构建应显示 `batches=4` 和 `reused=false`，再次构建显示 `batches=0` 和 `reused=true`。两份引擎在示例输入上应当给出一致结果。这个检查验证缓存复用。要判断量化误差，还需在独立评测集上将候选引擎与全精度参考模型对比。

### 输入与限制

- 用 `--calibration-data 文件或目录` 提供校准集，也可复用 `--load-inputs`。目录下的非隐藏 JSON、NPY 和 NPZ 按文件名顺序读取，NPY 的张量名为 `array`。省略数据集时按 `--seed`、`--iterations` 和取值范围生成数据。在 `run` 中可用 `--calibration-data` 将校准集与评测集分开。
- `convert --int8` 支持通过 `--data-loader-script FILE.py[:FUNC]` 指定[可信脚本](INPUT_SCRIPTS.md#简体中文)。只选一个数据源，并使用新的缓存路径。若校准与推理共用脚本，`run` 只调用一次脚本，两阶段读取同一份样本。
- 普通输入的尺寸应匹配最后一组优化配置的最优形状，形状张量应提供该配置的最优值。非索引输入按 FP32 打包，INT32、INT64 和布尔类型保持原样。[MoonBit 接口](../backend/trt/calibration.mbt)在同步构建期间将各批次的打包数据保留在主机内存中，显存按输入跨批复用。
- 默认使用与 Polygraphy 一致的 `IInt8EntropyCalibrator2`。用 `--calibration-base-class` 可选 `IInt8MinMaxCalibrator`、`IInt8EntropyCalibrator` 或 `IInt8LegacyCalibrator`。Legacy 额外支持 `--quantile` 和 `--regression-cutoff`，默认均为 0.5。
- 仅在 SDK、算法、网络、配置和代表性数据保持一致时复用缓存。工具会检查缓存头、缩放值格式与输入名称。缓存无法证明权重和数据保持不变，重新校准请使用新路径。校准缓存、计时缓存和策略回放文件的格式各不相同。
- [硬件测试](../tests/accelerators/test_calibration.py)逐字节对照 Polygraphy 校准缓存，检查 `mm` 实际输入精度，并比较分别构建的引擎输出。不同策略的浮点归约可能产生舍入差异。

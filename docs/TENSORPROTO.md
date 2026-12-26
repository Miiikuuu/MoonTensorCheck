# ONNX TensorProto

[English](#english) · [简体中文](#简体中文)

## English

Use a standalone ONNX `TensorProto` (`.pb`) to exchange a single tensor with ONNX or replay a saved model test. File conversion, inspection and comparison work without Python or a model runtime.

### Convert one tensor

Run from the repository root with fresh destinations. Select the 2 × 2 `conv` output, inspect the four numbers, convert to NPZ and compare. The last command should exit with code 0.

```sh
moon run cmd/moontensorcheck -- convert examples/layers/fp32.json conv.pb --name conv
moon run cmd/moontensorcheck -- inspect data conv.pb --show-values --json
moon run cmd/moontensorcheck -- data convert conv.pb -o conv.npz
moon run cmd/moontensorcheck -- conv.pb conv.npz --atol 0 --rtol 0 --json
```

An embedded tensor name wins. An unnamed tensor uses `array` by default. In `convert`, `--name` supplies a missing name or selects an existing tensor. Use NPZ or JSON for several tensors. Generic iteration directories skip `.pb` files to avoid reading inputs and outputs as successive samples.

### Replay a named input and output

After [setting up ONNX Runtime](BACKENDS.md#set-up-onnx-runtime), run from a model directory with one named input and one named reference output. `--pair 1 0` puts the saved reference first and the live result second. The absolute tolerance is 0.0001. For a real test directory see the [MNIST integration](../examples/integrations/onnxruntime-mnist/README.md#english).

```sh
moon run cmd/moontensorcheck -- run model.onnx --threads 1 --stream --load-inputs test_data_set_0/input_0.pb --load-outputs test_data_set_0/output_0.pb --pair 1 0 --atol 1e-4 --rtol 0 --json
```

### Keep integer bits in MoonBit

Import the two packages in `moon.pkg` and call the functions in a `.mbt` file. The packed API preserves all 64 integer bits. CLI tensor operations and `unpack()` use Double and reject magnitudes above 2⁵³ − 1.

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
  "Miiikuuu/moon_tensor_check/backend/onnx",
}
```

```moonbit
pub fn normalize_tensor(data : Bytes) -> Bytes raise @mtc.InputError {
  let tensor = @onnx.load_tensor(data, fallback_name="scores")
  @onnx.save_tensor(tensor)
}
```

The reader accepts dense inline data in `raw_data` or typed repeated fields for bool, signed and unsigned 8/16/32/64-bit integers, float16, bfloat16, float32 and float64. It rejects noncanonical Boolean bytes, ambiguous data fields, external payloads and segments. The writer uses little-endian `raw_data`. It keeps the tensor name, type, shape and payload, and drops optional annotations. An ONNX model or TensorFlow graph is a different message even if the extension is `.pb`.

## 简体中文

一个 ONNX `TensorProto` 文件（`.pb`）保存一个张量。可直接读取 ONNX 的测试数据，或把已有输出交给其他工具。文件转换、查看和比较均不依赖 Python 或模型运行时。

### 转换一个张量

在仓库根目录使用尚未存在的输出文件。先选择形状为 2 × 2 的 `conv` 层，查看四个数值，再转为 NPZ 做零容差对比。最后一条命令应返回 0。

```sh
moon run cmd/moontensorcheck -- convert examples/layers/fp32.json conv.pb --name conv
moon run cmd/moontensorcheck -- inspect data conv.pb --show-values --json
moon run cmd/moontensorcheck -- data convert conv.pb -o conv.npz
moon run cmd/moontensorcheck -- conv.pb conv.npz --atol 0 --rtol 0 --json
```

优先使用文件中的张量名。匿名张量的默认名称为 `array`。使用 `convert` 时，`--name` 可为匿名张量命名，或从多个张量中选择一个已有名称。需要保存多个张量时使用 NPZ 或 JSON。通用迭代目录会跳过 `.pb`，避免把同一组输入和预期输出误当作连续两轮样本。

### 回放一个具名输入和预期输出

[配置 ONNX Runtime](BACKENDS.md#set-up-onnx-runtime) 后，在模型目录执行以下命令。测试用例应包含一个具名输入和一个具名预期输出。`--pair 1 0` 把保存的结果作为参考值，把现场推理结果作为待测值。绝对容差为 0.0001。实际用例可参考 [MNIST 接入](../examples/integrations/onnxruntime-mnist/README.md#简体中文)。

```sh
moon run cmd/moontensorcheck -- run model.onnx --threads 1 --stream --load-inputs test_data_set_0/input_0.pb --load-outputs test_data_set_0/output_0.pb --pair 1 0 --atol 1e-4 --rtol 0 --json
```

### 在 MoonBit 中保留整数位

将两条包导入写入 `moon.pkg`，在 `.mbt` 文件中调用以下函数。打包接口可保留整数的全部 64 位。命令行处理数值和 `unpack()` 使用 Double，整数绝对值超过 2⁵³ − 1 时会报错。

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
  "Miiikuuu/moon_tensor_check/backend/onnx",
}
```

```moonbit
pub fn normalize_tensor(data : Bytes) -> Bytes raise @mtc.InputError {
  let tensor = @onnx.load_tensor(data, fallback_name="scores")
  @onnx.save_tensor(tensor)
}
```

支持内嵌的稠密数据，包括 `raw_data` 和按类型存储的重复字段。支持 bool、有符号和无符号 8/16/32/64 位整数、float16、bfloat16、float32 和 float64。非规范布尔字节、冲突的数据字段、外置数据和分段张量会被拒绝。写出时使用小端 `raw_data`，保留名称、类型、形状和数值，省略可选的注释。扩展名为 `.pb` 的 ONNX 模型或 TensorFlow 计算图采用不同的消息格式。

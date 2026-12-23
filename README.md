# MoonTensorCheck

[![CI](https://github.com/Miiikuuu/MoonTensorCheck/actions/workflows/ci.yml/badge.svg)](https://github.com/Miiikuuu/MoonTensorCheck/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

用 MoonBit 比较两份模型或算子输出，按名称匹配张量，定位首个失败层和超差元素。可作为原生 CLI 在 CI 中使用，也可以从 MoonBit 项目调用[库接口](pkg.generated.mbti)。

v0.1 只读取 JSON。模型推理和数据导出由调用方完成，运行校验无需 Python、CUDA 或 TensorRT。NPY/NPZ 留待初审后或 v0.2 再评估。

## 快速开始

安装 [MoonBit 工具链](https://www.moonbitlang.com/download) 和本机 C 编译器。当前已验证 `moonc v1.0.0-rc3`，CLI 使用 native 后端。

```sh
git clone https://github.com/Miiikuuu/MoonTensorCheck.git
cd MoonTensorCheck
moon run cmd/moontensorcheck -- examples/regression/reference.json examples/regression/pass.json
```

最后一行应为 `PASS`。第一个文件是基准，第二个是待测结果。加 `--json` 可将完整报告写入标准输出，`--help` 显示参数。

| 退出码 | 含义 |
| --- | --- |
| `0` | 所有张量通过 |
| `1` | 比较完成，存在数值、名称或形状差异 |
| `2` | 参数、文件或数据格式无效，错误写入标准错误 |

## 三个可复现的场景

以下三个命令都刻意展示失败，预期退出码为 `1`。输入文件已随仓库提供，可通过 [generate.py](examples/generate.py) 查看计算过程。

### 1. 定位矩阵乘法的单点错误

算子开发者用同一对矩阵计算两份 2 × 3 的乘积。示例在待测结果的最后一个元素注入了 0.004 的偏差。

```sh
moon run cmd/moontensorcheck -- examples/matmul/reference.json examples/matmul/actual.json --atol 0.001 --rtol 0
```

报告显示 `mismatches=1/6`。从零开始的坐标 `[1,2]` 对应第 2 行第 3 列，参考值为 1，实测值为 1.004。

### 2. 找到 FP16 首个超差层

推理工程师用同一张 2 × 2 灰度图分别运行 FP32 和 FP16 计算，依次导出归一化、1 × 1 卷积和平均池化结果。

```sh
moon run cmd/moontensorcheck -- examples/layers/fp32.json examples/layers/fp16.json --atol 0.001 --rtol 0
```

`normalize` 通过，`conv` 首先超差，4 个元素中有 1 个超差，最大绝对误差约为 0.005209，位置为 `[0,0]`。`pool` 也超差，因此应先检查卷积层及其输入。

### 3. 在 CI 中拦截回归

维护者将固定样本的输出保存为 `reference.json`，每次构建后用新输出进行比较。快速开始中的 `pass.json` 调整了张量顺序，依然通过。将待测文件换为失败样例即可检查 CI 的拦截行为。

```sh
moon run cmd/moontensorcheck -- examples/regression/reference.json examples/regression/fail.json --json
```

报告依次列出 `features` 形状变化、`scores` 数值超差、`label` 缺失以及新增的 `debug`。在自己的 CI 中将第二个路径替换为实际输出，并保留命令退出码。参见 [CI 配置](.github/workflows/ci.yml)。

## 输入约定

每个 UTF-8 JSON 文件包含一个非空的 `tensors` 数组。基准文件应按执行顺序排列，待测文件的顺序可以不同。

```json
{
  "tensors": [
    {"name": "scores", "dtype": "float32", "shape": [1, 3], "data": [0.1, 0.2, 0.7]},
    {"name": "loss", "dtype": "float64", "shape": [], "data": [0.03]}
  ]
}
```

- `name` 非空、唯一，区分大小写。重复 JSON 键和重复张量名都会被拒绝。
- `shape` 为非负整数数组。数据按行优先展平，数量须等于各维之积。标量 `[]` 对应一个值，含零维度的形状对应空数组。形状必须逐维相同。
- `dtype` 接受 `float16`、`bfloat16`、`float32`、`float64`。它记录来源精度。导出时应保存实际计算值，校验时统一用 Double 计算，允许跨精度比较。
- `data` 使用有限 JSON 数字。特殊值写作字符串 `"NaN"`、`"Inf"`、`"-Inf"`，也接受 `"+Inf"`、`"Infinity"`、`"-Infinity"`。

## 判定规则与报告

`--atol` 和 `--rtol` 默认均为 `1e-5`，必须是有限非负数。与 Polygraphy 的逐元素模式一致，任一误差达标即通过，边界取等号。

```text
abs_diff = |actual - reference|
rel_diff = abs_diff / (reference == 0 ? 2.220446049250313e-16 : |reference|)
pass     = abs_diff <= atol OR rel_diff <= rtol
```

NaN 总是失败。无穷值默认失败，启用 `--equal-inf` 后同号无穷值按零误差处理。空张量在形状相同时通过，超差比例为 0。

JSON 报告的 `checks` 先按基准顺序列出结果，再追加多余的输出。失败时 `first_failure` 给出首个失败名称。只有形状匹配的项才含 `stats`。

| 字段 | 含义 |
| --- | --- |
| `status` | `pass`、`mismatch`、`missing`、`unexpected` 或 `shape_mismatch` |
| `count` / `mismatches` / `mismatch_ratio` | 元素总数、超差数、超差比例 |
| `max_abs_diff` / `max_abs_index` / `max_rel_diff` | 全部元素的最大误差及首个最大绝对误差位置，忽略 NaN，无可用值时省略 |
| `nan_pairs` / `inf_pairs` | 任一侧含 NaN 或无穷值的元素对数，分别计数 |
| `samples` | 前 10 个超差元素的坐标、两侧数值与误差，统计仍覆盖所有元素 |

报告中的非有限浮点数编码为字符串。v0.1 将两份输入读入内存，建议大模型按层导出、分批校验。

## 从 MoonBit 调用

可以通过本地工作区引入源码。假设现有项目 `consumer` 与克隆的 `MoonTensorCheck` 位于同一目录，在它们的父目录运行 `moon work init MoonTensorCheck consumer`。如果已有工作区，则用 `moon work use MoonTensorCheck` 添加模块。

在 `consumer/moon.mod` 的 `import` 列表中加入 `"Miiikuuu/moon_tensor_check@0.1.0"`，在调用方的 `moon.pkg` 中导入库。

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
}
```

下例传入两份 JSON 文本。比较不通过时返回 `false`，输入无效时抛出 `InputError`。

```moonbit
pub fn check(baseline : String, candidate : String) -> Bool raise @mtc.InputError {
  let result = @mtc.compare(
    @mtc.parse(baseline),
    @mtc.parse(candidate),
    atol=0.001,
    rtol=0.0,
  )
  result.passed
}
```

## 开发与验证

```sh
moon fmt --check
moon check --deny-warn
moon test
moon test --release
moon test . --target wasm-gc
moon test . --target js
moon build --release
```

以下步骤在 Linux 上用 Python 3.14 复现测试数据并执行 [Polygraphy 对照测试](tests/test_cli.py)。仅开发验证需要这些 Python 依赖。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r tests/requirements.txt
.venv/bin/python examples/generate.py
git diff --exit-code -- examples
.venv/bin/python tests/test_cli.py
```

对照测试将两侧样本都转为 float64，以待测值、基准值的顺序调用 Polygraphy `SimpleCompareFunc`。先核对整体结论和可用的最大误差，再逐元素调用它核对超差数量和坐标。严格名称匹配、退出码和输入校验由本项目独立测试。

## 来源与许可

MoonTensorCheck 采用 [Apache-2.0](LICENSE)。[比较逻辑](compare.mbt) 参考并移植自 NVIDIA [Polygraphy 的张量比较模块](https://github.com/NVIDIA/TensorRT/blob/main/tools/Polygraphy/polygraphy/comparator/compare.py)，保留上游版权与许可声明。另见[项目简介](项目简介.md)。

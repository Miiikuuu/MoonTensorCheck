# MoonTensorCheck · Reproduce the three examples

[English](#english) · [简体中文](#简体中文)

## English

Compare two sets of named tensors and see exactly where results diverge. From the repository root, run this CPU-only demo with Bash, [MoonBit](https://www.moonbitlang.com/download) and a C compiler. It builds the CLI with one job and uses the checked-in JSON files. No model download, GPU or Python installation is needed.

```sh
bash examples/review.sh
```

The [script](../examples/review.sh) prints each command and checks both its exit status and diagnostic text. Three deliberate mismatches produce `FAIL`. The reordered sample produces `PASS`. When all four verdicts are correct the script exits with `0`.

| Question | Inputs and check | Expected result |
| --- | --- | --- |
| Where did a new matrix kernel go wrong? | Compare the [reference and modified 2 × 3 product](../examples/matmul) with `atol=0.001`, `rtol=0`. | Only `[1,2]` fails. The value changed from 1 to 1.004. |
| Which layer should I check first? | Compare the [FP32 and FP16 exports](../examples/layers) in reference order using the same tolerances. | `normalize` passes. In `conv`, 1 of 4 values fails. Inspect `[0,0]` before investigating the later `pool` failure. |
| Will CI catch a regression? | Compare [reordered and faulty outputs](../examples/regression) separately with the same baseline. | Reordering passes. The other run reports a changed `features` shape, inaccurate `scores`, missing `label` and extra `debug`, then exits with `1`. |

[Inspect the calculations](../examples/generate.py) or [run each command](../README.md#three-reproducible-examples). The fixtures let you reproduce the comparison stage without running a model. [Run a model](BACKENDS.md#english) separately to collect your own tensors.

**Verification.** The [CLI tests](../tests/test_cli.py) check exact coordinates and error counts. [Parity tests](../tests/test_polygraphy.py) compare numerical decisions with Polygraphy 0.53.6. See the [source map](PORTING.md#source-map), [raw performance trials](../benchmarks/comparison-trials.csv) and [measurement conditions](../benchmarks/README.md#output-layout-and-bounded-order-statistics). The [original proposal](../项目简介.md) covers JSON comparison. Other formats and model runtimes are [later stages](MIGRATION.md#english).

### Check a real model

[Run ONNX Runtime's MNIST regression locally](../examples/integrations/onnxruntime-mnist/README.md#english) with the released v0.23.0 CLI. The model still predicts 7 when the score for 3 increases by 0.0005. A check of all ten scores identifies the changed element at `[0,3]`. This optional example requires Python and a first download. It leaves the three offline examples unchanged.

## 简体中文

在仓库根目录运行下面一条命令即可复现[申报书](../项目简介.md)的三个场景。只需 Bash、[MoonBit](https://www.moonbitlang.com/download) 和 C 编译器。脚本单任务编译 CLI，读取仓库自带的 JSON，无需下载模型、安装 Python 或使用 GPU。

```sh
bash examples/review.sh
```

[演示脚本](../examples/review.sh)会打印实际命令，核对退出码和诊断内容。三个故意引入的错误会显示 `FAIL`，另有一组仅改变顺序的数据会显示 `PASS`。看到“4 次比较结果均符合预期”即说明复现成功，脚本返回 `0`。

| 使用者和问题 | 输入和操作 | 如何判断 |
| --- | --- | --- |
| 算子开发者想知道矩阵乘法错在哪里 | 读取[两份 2 × 3 矩阵乘积](../examples/matmul)，设置绝对容差 0.001、相对容差 0。 | 只有 `[1,2]` 超差。按从零开始的索引定位到第 2 行第 3 列，参考值为 1，实测值为 1.004。 |
| 推理工程师希望找到第一个出现偏差的层 | 读取同一图片的 [FP32 和 FP16 分层输出](../examples/layers)，沿用上述容差，按参考文件中的层顺序比较。 | `normalize` 通过。`conv` 有 1/4 的元素超差，先复查 `[0,0]`，再检查后续失败的 `pool`。 |
| 维护者要验证 CI 能否拦截回归 | 分别将[仅改变顺序和引入错误的输出](../examples/regression)与同一份基准比较。 | 顺序变化不影响结果。另一组会报告 `features` 形状变化、`scores` 数值超差、缺少 `label`、多出 `debug`，退出码为 `1`。 |

可以[查看样例的计算过程](../examples/generate.py)，也可以[逐条执行命令](../README.md#三个可复现的场景)。这些样例复现的是校验阶段。需要采集自己的张量时，可另行使用[模型运行器](BACKENDS.md#简体中文)。

**验证依据**包括[坐标和错误数断言](../tests/test_cli.py)、[与 Polygraphy 0.53.6 对照](../tests/test_polygraphy.py)、[源码与移植范围](PORTING.md#source-map)、[性能原始数据](../benchmarks/comparison-trials.csv)和[测试条件](../benchmarks/README.md#输出布局与分位数内存开销)。[首版](https://github.com/Miiikuuu/MoonTensorCheck/tree/9d1c14f876da4f0d2b2b80d687fd41ab6f2e2692)聚焦 JSON 张量校验，其他文件格式和模型后端按[迁移进度](MIGRATION.md#简体中文)分阶段扩展。

### 接入真实模型

使用已发布的 v0.23.0 CLI [在本地运行 ONNX Runtime 的 MNIST 回归测试](../examples/integrations/onnxruntime-mnist/README.md#简体中文)。将类别 3 的分数调高 0.0005 后，模型仍预测为 7。逐个核对十个分类分数，可以定位到唯一偏差 `[0,3]`。这个可选示例需要 Python 和首次下载。前面三个离线示例仍可单独运行。

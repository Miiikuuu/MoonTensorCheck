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

### Verify the package

The [first public Mooncakes release](https://mooncakes.io/docs/Miiikuuu/moon_tensor_check) is 0.57.0. To repeat its installation check, use [the matching GitHub snapshot](https://github.com/Miiikuuu/MoonTensorCheck/tree/e4243984f9e9b9e89e25650dba26df7cf22f4597). The development branch can be ahead of the registry.

**[0.57.0 documentation correction](https://github.com/Miiikuuu/MoonTensorCheck/issues/18)**. The package guide incorrectly adds the tolerances. In default elementwise mode a finite value passes if `abs_diff <= atol` or `rel_diff <= rtol`. The released library and CLI already use this rule.

Check `moonc -v` for v1.0.0-rc3 or newer. In an existing MoonBit project run `moon add Miiikuuu/moon_tensor_check` and try the [score regression test](../README.mbt.md). Use `moon view Miiikuuu/moon_tensor_check` to compare the public version with [moon.mod](../moon.mod).

To try the published CLI on Linux, run `moon install Miiikuuu/moon_tensor_check/cmd/moontensorcheck`. Reuse it from the repository root with `bash examples/review.sh --cli "$(command -v moontensorcheck)"`.

From a Linux checkout with Git, Python 3.14 and a C compiler, run the same [archive check](../tests/verify_package.py) as [CI](../.github/workflows/ci.yml).

```sh
python3 tests/verify_package.py --install-cli
```

The script checks the compiler version and compares each archived file against a clean staging directory. It unpacks the module, removes that staging directory, installs the CLI in a temporary directory, checks the four verdicts and runs the library example in a separate module. Add `--published` to install from [Mooncakes](https://mooncakes.io/docs/Miiikuuu/moon_tensor_check) when your checkout matches the latest published version. This needs a network connection.

The [MoonBit comparator](../comparator) and [CLI](../cmd/moontensorcheck) implement the examples. [CI history](https://github.com/Miiikuuu/MoonTensorCheck/actions/workflows/ci.yml) records checks, native builds, tests on native, JS and Wasm GC and the Polygraphy comparison. The [project license](../LICENSE), [upstream source map](PORTING.md#source-map) and [vendored header license](../vendor/onnxruntime/LICENSE) document attribution.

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

### 验证安装包

[Mooncakes 首个公开版本](https://mooncakes.io/docs/Miiikuuu/moon_tensor_check)为 0.57.0。复现该版本的安装验证时，请使用[对应的 GitHub 快照](https://github.com/Miiikuuu/MoonTensorCheck/tree/e4243984f9e9b9e89e25650dba26df7cf22f4597)。仓库开发版可能包含后续功能。

**[0.57.0 文档勘误](https://github.com/Miiikuuu/MoonTensorCheck/issues/18)**。模块简介误将两项容差相加。默认逐元素比较时，有限数值满足 `abs_diff <= atol` 或 `rel_diff <= rtol` 即可通过。已发布的库和命令行工具都使用这一规则。

运行 `moonc -v` 确认编译器为 v1.0.0-rc3 或更新版本。在现有 MoonBit 项目中执行 `moon add Miiikuuu/moon_tensor_check`，再运行[分数回归测试](../README.mbt.md#简体中文)。`moon view Miiikuuu/moon_tensor_check` 可以核对公开版本和仓库 [moon.mod](../moon.mod) 的版本。

Linux 用户可执行 `moon install Miiikuuu/moon_tensor_check/cmd/moontensorcheck` 安装已发布的 CLI，再从仓库根目录运行 `bash examples/review.sh --cli "$(command -v moontensorcheck)"`。

在装有 Git、Python 3.14 和 C 编译器的 Linux 上，从仓库根目录运行与 [CI](../.github/workflows/ci.yml) 相同的[安装包验证脚本](../tests/verify_package.py)。

```sh
python3 tests/verify_package.py --install-cli
```

脚本核对编译器版本，逐文件比对打包内容，解压后移除打包用的源码副本。随后它将 CLI 安装到临时目录，检查四次比较结果，并在独立模块里运行库示例。若当前源码版本与最新公开版本一致，可加 `--published` 联网从 [Mooncakes](https://mooncakes.io/docs/Miiikuuu/moon_tensor_check) 安装验证。

示例代码主要位于 [MoonBit 比较器](../comparator)和[命令行入口](../cmd/moontensorcheck)。[CI 运行记录](https://github.com/Miiikuuu/MoonTensorCheck/actions/workflows/ci.yml)包含代码检查、原生构建、native、JS 和 Wasm GC 测试及 Polygraphy 对照。许可与来源见[项目许可证](../LICENSE)、[移植源码映射](PORTING.md#source-map)和[随附头文件许可证](../vendor/onnxruntime/LICENSE)。

### 接入真实模型

使用已发布的 v0.23.0 CLI [在本地运行 ONNX Runtime 的 MNIST 回归测试](../examples/integrations/onnxruntime-mnist/README.md#简体中文)。将类别 3 的分数调高 0.0005 后，模型仍预测为 7。逐个核对十个分类分数，可以定位到唯一偏差 `[0,3]`。这个可选示例需要 Python 和首次下载。前面三个离线示例仍可单独运行。

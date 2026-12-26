# Library integrations

[English](#english) · [简体中文](#简体中文)

## English

These examples run real CPU libraries or link an independent MoonBit project. Each one compares a working path and a specific regression. They run here without changing the upstream repositories.

| Workflow | What goes into MoonTensorCheck | Regression to catch |
| --- | --- | --- |
| [scikit-learn → ONNX Runtime](python/sklearn_export.py) | Fit a scaler and logistic classifier on [Iris][iris]. [Export dense probabilities][skl] and compare 30 labels and 90 probabilities. | Swap two class columns. Labels still match. |
| [XGBoost serving](python/xgboost_reload.py) | Train on [digits 0 and 1][digits]. Reload the UBJ model and check [in-place predictions][xgb] for 72 held-out images against DMatrix probabilities and the sum of feature contributions, including the bias. | Flatten each image in column-major order. |
| [SciPy → OpenCV](python/scipy_sobel.py) | Compare both [Sobel gradients][sobel] for 16 digit images, 2,048 values in all. | Repeat the outermost pixel instead of mirroring across it. |
| [OpenCV DNN](python/opencv_mnist.py) | Run MNIST-12 with [OpenCV DNN][dnn] on ten digits and the ONNX Model Zoo example. Compare 110 scores and 11 labels to ONNX reference outputs. | Divide digit 7 by 255 twice. |
| [Luna Flow](luna-flow/matrix_wbtest.mbt) | Check a Cholesky factor, its reconstruction and the product of a matrix with its inverse via the public MoonBit API. | Transpose just the factor. Six off-diagonal entries fail. |

### Replay the release outputs

Extract a [v0.46.0 Linux package][release] and run this from its root. Python 3.10+ with only the standard library is sufficient. The command checks all eight reports and exits successfully only when all four baselines pass and the four controls fail as recorded.

```sh
python3 -B -S integrations/replay.py integrations --mtc ./moontensorcheck
```

### Run the real CPU libraries

Start at the source tree root on Linux x86-64 with MoonBit, a C compiler, Python 3.14 and GNU patch. The pinned [CPU wheels](python/requirements.txt) are optional example dependencies. Keep the printed work directory to inspect the two exported models, input batches and reports.

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
moon build --release --deny-warn -j 1
MTC="$PWD/_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"
D="$PWD/examples/integrations"
WORK=$(mktemp -d)
echo "$WORK"
python3.14 -m venv "$WORK/venv"
PY="$WORK/venv/bin/python"
"$PY" -m pip install --only-binary=:all: -r "$D/python/requirements.txt" polygraphy==0.53.6
for name in sklearn-onnx xgboost scipy-opencv; do
  "$PY" "$D/python/run.py" "$name" --mtc "$MTC" --output "$WORK/$name" --compare-polygraphy
done
```

To [specialize the Iris pipeline](python/specialize_iris.py) to the saved 30-row batch, run the following from the same shell. MoonTensorCheck reads NPZ and Polygraphy reads JSON exported from the same features. Check every input, intermediate and output contract, then compare all 30 labels and 90 probabilities with the original model at zero tolerance. Keep the dynamic export for other batch sizes.

```sh
"$PY" -m pip install --only-binary=:all: onnx_graphsurgeon==0.6.1
export MTC_ONNXRUNTIME_LIBRARY=$("$PY" tests/backends/find_runtime.py | cut -d= -f2-)
"$PY" "$D/python/specialize_iris.py" "$WORK/sklearn-onnx" --mtc "$MTC" --output "$WORK/iris-static" --compare-polygraphy
```

To keep the batch dimension dynamic, use [static ONNX inference](../../docs/GRAPH.md#infer-shapes-with-onnx). The example disables the native runtime during export, then uses it to compare predictions on batches of 1, 7 and 30 rows. Expect 38 matching labels and 114 matching probabilities across those three calls.

```sh
"$PY" "$D/python/specialize_iris.py" "$WORK/sklearn-onnx" --mtc "$MTC" --output "$WORK/iris-dynamic" --compare-polygraphy --keep-dynamic
```

The fourth case uses the [ONNX Runtime integration](onnxruntime-mnist/README.md#english). Its first run downloads pinned assets and verifies their hashes. Add `--offline` to the first command once the cache is populated. Use a fresh output directory for another capture.

```sh
"$PY" "$D/onnxruntime-mnist/run.py" --mtc "$MTC" --work "$WORK/mnist" > "$WORK/mnist.log"
cat "$WORK/mnist.log"
RUN=$(sed -n '1s/^Run directory: //p' "$WORK/mnist.log")
"$PY" "$D/python/run.py" opencv-mnist --mtc "$MTC" --mnist-run "$RUN" \
  --output "$WORK/opencv-mnist" --compare-polygraphy
python3 -B -S "$D/python/replay.py" "$WORK" --mtc "$MTC"
```

[run.py](python/run.py) keeps `baseline/` and `control/` separate. Each contains `reference.npz`, `actual.npz` and `report.json`. Labels and gradients must match exactly. Absolute limits are `1e-6` for Iris, `2e-6` for XGBoost and `1e-4` for MNIST scores, with zero relative tolerance. NumPy checks counts and locations. The optional Polygraphy check uses contiguous arrays and puts the reference second. The NPZ files retain the original layout.

### Add a check to your Python project

Copy [gate.py](python/gate.py) beside your code. With NumPy 2.5.5, pass named arrays and a new output directory. A numerical mismatch returns a report. A CLI input error raises an exception.

```python
from gate import compare

report = compare(
    "./moontensorcheck",
    "results/build-42",
    {"scores": reference_scores, "labels": reference_labels},
    {"scores": deployed_scores, "labels": deployed_labels},
    atol=1e-5,
    exact=("labels",),
)
if not report["passed"]:
    raise SystemExit(f"Regression in {report['first_failure']}")
```

### Run the MoonBit consumer

[The separate module](luna-flow/moon.mod) uses the checked-out library and [Luna Flow 0.5.3][luna]. Its [runner](luna-flow/run.py) verifies five Mooncakes archives by SHA-256 and builds in a temporary workspace. Only the first invocation needs network access. The root library has no new dependencies.

```sh
python3.14 examples/integrations/luna-flow/run.py
python3.14 examples/integrations/luna-flow/run.py --offline
```

Normal CI runs the first three workflows. Manual CI also runs Luna Flow, the ONNX Runtime example and OpenCV DNN, including offline replay.

## 简体中文

以下示例直接运行第三方 CPU 库，或在独立 MoonBit 工程中调用公开接口。每组都有正常流程和一个具体的错误对照。所有接入都在本仓库复现，上游仓库保持原样。

| 接入流程 | 实际输入与检查内容 | 要拦截的错误 |
| --- | --- | --- |
| [scikit-learn → ONNX Runtime](python/sklearn_export.py) | 用[鸢尾花数据][iris]训练标准化与逻辑回归流水线，[导出概率矩阵][skl]，核对 30 个标签和 90 个概率。 | 交换两个类别的概率列，分类标签仍然相同。 |
| [XGBoost 部署](python/xgboost_reload.py) | 用[手写数字 0 和 1][digits]训练模型，保存并重载 UBJ。对 72 张留出图片核对[直接推理][xgb]的概率和原始分数，参考值来自 DMatrix 及含偏置的特征贡献之和。 | 部署端把每张图片改成按列展开。 |
| [SciPy → OpenCV](python/scipy_sobel.py) | 用 16 张数字图片，逐项核对两个方向的 [Sobel 梯度][sobel]，共 2,048 个值。 | 边界处理多重复一次最外层像素。 |
| [OpenCV DNN](python/opencv_mnist.py) | 用 [OpenCV DNN][dnn] 运行 MNIST-12，输入十张手写数字和一张模型自带样例，与 ONNX 参考结果比对 110 个分数和 11 个标签。 | 仅把数字 7 的像素重复除以 255。 |
| [Luna Flow](luna-flow/matrix_wbtest.mbt) | 用 MoonBit 公开接口检查 Cholesky 因子、重建矩阵及矩阵与其逆矩阵的乘积。 | 只把下三角因子转置，定位到六个非对角元素。 |

### 离线回放发布包

解压 [v0.46.0 Linux 发布包][release]，在解压目录执行下列命令。使用 Python 3.10 及以上版本的标准库即可。脚本逐份复查八份报告，四份正常结果通过、四份错误对照按预期失败时，脚本才成功退出。

```sh
python3 -B -S integrations/replay.py integrations --mtc ./moontensorcheck
```

### 运行真实 CPU 库

从仓库根目录开始，使用 Linux x86-64、MoonBit、C 编译器、Python 3.14 和 GNU patch。[固定版本的 CPU 依赖](python/requirements.txt)仅供示例使用。保留命令打印的工作目录，便可检查导出的两个模型、输入批次及逐项报告。

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
moon build --release --deny-warn -j 1
MTC="$PWD/_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"
D="$PWD/examples/integrations"
WORK=$(mktemp -d)
echo "$WORK"
python3.14 -m venv "$WORK/venv"
PY="$WORK/venv/bin/python"
"$PY" -m pip install --only-binary=:all: -r "$D/python/requirements.txt" polygraphy==0.53.6
for name in sklearn-onnx xgboost scipy-opencv; do
  "$PY" "$D/python/run.py" "$name" --mtc "$MTC" --output "$WORK/$name" --compare-polygraphy
done
```

继续在同一个终端里运行以下命令，使用保存的 30 行特征[固定 Iris 模型的批量大小](python/specialize_iris.py)。MoonTensorCheck 读取 NPZ，Polygraphy 读取从同一批特征导出的 JSON。脚本核对输入、中间张量和输出的类型与形状，再以零容差对照原模型的 30 个标签和 90 个概率值。处理其他批量时请保留动态模型。

```sh
"$PY" -m pip install --only-binary=:all: onnx_graphsurgeon==0.6.1
export MTC_ONNXRUNTIME_LIBRARY=$("$PY" tests/backends/find_runtime.py | cut -d= -f2-)
"$PY" "$D/python/specialize_iris.py" "$WORK/sklearn-onnx" --mtc "$MTC" --output "$WORK/iris-static" --compare-polygraphy
```

要保留动态批量维度，请用 [ONNX 静态推断](../../docs/GRAPH.md#用-onnx-静态推断形状)。示例在导出期间禁用原生运行库，随后用它分别对照 1、7、30 行输入的预测值。三次调用合计应有 38 个标签和 114 个概率值完全一致。

```sh
"$PY" "$D/python/specialize_iris.py" "$WORK/sklearn-onnx" --mtc "$MTC" --output "$WORK/iris-dynamic" --compare-polygraphy --keep-dynamic
```

第四组复用 [ONNX Runtime 接入](onnxruntime-mnist/README.md#简体中文)的目录。首次执行会下载固定版本的文件并校验摘要。已有缓存后，可给第一条命令补上 `--offline`。重复采集请换一个新的输出目录。

```sh
"$PY" "$D/onnxruntime-mnist/run.py" --mtc "$MTC" --work "$WORK/mnist" > "$WORK/mnist.log"
cat "$WORK/mnist.log"
RUN=$(sed -n '1s/^Run directory: //p' "$WORK/mnist.log")
"$PY" "$D/python/run.py" opencv-mnist --mtc "$MTC" --mnist-run "$RUN" \
  --output "$WORK/opencv-mnist" --compare-polygraphy
python3 -B -S "$D/python/replay.py" "$WORK" --mtc "$MTC"
```

[运行脚本](python/run.py)将正常结果放在 `baseline/`，错误对照放在 `control/`。两个目录均含 `reference.npz`、`actual.npz` 和 `report.json`。标签和梯度要求完全一致。鸢尾花、XGBoost、MNIST 分数的绝对容差分别为 `1e-6`、`2e-6`、`1e-4`，相对容差为零。NumPy 核对误差数量和位置。可选的 Polygraphy 复核会使用按行连续的数组，将参考值放在第二个参数，保留 NPZ 文件的原始布局。

### 接入自己的 Python 项目

将 [gate.py](python/gate.py) 放在调用代码旁边。使用 NumPy 2.5.5，传入带名称的数组和一个新目录。数值不一致时会返回报告，CLI 输入有误时会抛出异常。

```python
from gate import compare

report = compare(
    "./moontensorcheck",
    "results/build-42",
    {"scores": reference_scores, "labels": reference_labels},
    {"scores": deployed_scores, "labels": deployed_labels},
    atol=1e-5,
    exact=("labels",),
)
if not report["passed"]:
    raise SystemExit(f"Regression in {report['first_failure']}")
```

### 运行 MoonBit 下游工程

[独立模块](luna-flow/moon.mod)同时引用当前源码和 [Luna Flow 0.5.3][luna]。[运行脚本](luna-flow/run.py)用 SHA-256 校验五份 Mooncakes 压缩包，在临时工作区编译。首次运行后可离线复现，主库没有增加依赖。

```sh
python3.14 examples/integrations/luna-flow/run.py
python3.14 examples/integrations/luna-flow/run.py --offline
```

常规 CI 运行前三组。手动触发 CI 还会运行 Luna Flow、ONNX Runtime 及 OpenCV DNN，并复查离线结果。

[iris]: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html
[digits]: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
[skl]: https://onnx.ai/sklearn-onnx/auto_tutorial/plot_dbegin_options_zipmap.html
[xgb]: https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.inplace_predict
[sobel]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.sobel.html
[dnn]: https://docs.opencv.org/4.x/d6/d0f/group__dnn.html
[luna]: https://github.com/Luna-Flow/linear-algebra/tree/v0.5.3
[release]: https://github.com/Miiikuuu/MoonTensorCheck/releases/tag/v0.46.0

# Contributing to MoonTensorCheck

[English](#english) · [简体中文](#简体中文)

## English

Start with the [three runnable examples](README.md#three-reproducible-examples) and the [Polygraphy source map](docs/PORTING.md). For a bug report, include a small synthetic input pair, the command, expected behavior, actual output and `moon version --all`. Remove private model outputs and credentials before posting.

### Where changes belong

| Change | Implementation | Useful first test |
| --- | --- | --- |
| Public API and error handling | `lib.mbt` | `moon test .` |
| Name matching, shapes, tolerance rules and statistics | `comparator/` | `moon test comparator` |
| Document decoding and special values | `json/` | `moon test json` |
| Seekable input and run files | `json/reader/`, `cmd/moontensorcheck/indexed.mbt` | `moon test json/reader` and [batch tests](tests/test_indexed_feeds.py) |
| Input contracts, packed storage and data loading | `common/`, `data/`, `storage.mbt` | `moon test .` |
| Huawei Ascend and ATC | `backend/ascend/`, `cmd/moontensorcheck/atc.mbt` | [CPU and device checks](docs/ASCEND.md#english) |
| Runner lifecycle and optional model execution | `backend/base/`, `backend/onnxrt/` | [Backend tests](docs/BACKENDS.md#english) |
| Native CUDA buffers and transfers | `cuda/`, `examples/cuda/`, `tests/native/` | [CPU and device checks](docs/CUDA.md#verify) |
| TensorRT Python plugins | `backend/trt/`, `internal/worker/`, `examples/plugins/qdp/` | [Registration and GPU checks](docs/PYTHON_PLUGINS.md#english) |
| TensorRT-RTX | `backend/tensorrt_rtx/`, `tests/rtx/` | [Offline builds and opt-in GPU tests](docs/RTX.md#reproduce-the-checks) |
| Perceptual image checks | `metrics/lpips/`, `examples/perceptual/` | [LPIPS tests](docs/PERCEPTUAL.md#english) |
| Trusted framework adapters | `backend/pyt/`, `backend/tf/`, `internal/worker/` | [Framework tests](docs/FRAMEWORKS.md#english) |
| Arguments, files, output and exit codes | `cmd/moontensorcheck/` | `moon test cmd/moontensorcheck` |
| End-to-end behavior and reference comparisons | `tests/` | [Full checks](#full-checks) |
| Performance and memory usage | `benchmarks/` | [Benchmark guide](benchmarks/README.md#english) |

### Code conventions

- Keep user-facing paths and process options in the CLI. Keep interpreter transport private to the optional framework adapters. Put format-specific decoding in the reader and shared input validation in `comparator/tensor.mbt`.
- Keep runtime dependencies optional. Keep native handles behind the relevant backend and update [third-party provenance](vendor/onnxruntime) if SDK headers change.
- Follow `moon fmt` and the repository’s [EditorConfig](.editorconfig). Use descriptive names and document public APIs, units, ordering and error conditions. Keep internal helpers private.
- Cover public behavior in `*_test.mbt`. Use `*_wbtest.mbt` for private implementation details. Include a regression test for each bug fix.
- Regenerate public interfaces with `moon info` and review the `.mbti` diff. Keep both README languages and their code blocks in sync.
- For a change to numerical behavior, include a hand-computed case and a Polygraphy comparison where applicable. Document intended differences and retain upstream notices.
- For a performance change, compare against the prior revision on the same machine. Include the input size, number of repetitions, timings and peak memory if available.

### Full checks

Use a MoonBit toolchain, C and C++17 compilers, Node.js and Python 3.14. Run from a clean checkout. The example generator rewrites the checked-in sample JSON files.

On machines with limited memory, add `-j 1` to `moon test`, `moon build` and `moon check`. Use `cmake --build target/trt --parallel 1` for the optional TensorRT module. Run the test groups one at a time and point `TMPDIR` to a private disk-backed directory for model fixtures. These options limit concurrency and temporary storage in RAM. They do not cap the memory a single process can allocate.

```sh
moon fmt --check
moon check --deny-warn
moon info
moon doc
bash tests/native/check.sh
moon test --deny-warn
moon test --release --deny-warn
moon test --target wasm-gc --deny-warn
moon test --target js --deny-warn
moon build --release --deny-warn
python3 tests/test_cli.py
python3 tests/test_readme.py
```

Use an isolated environment for the optional reference and style checks.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r tests/requirements.txt
.venv/bin/ruff check benchmarks tests examples backend internal data comparator/script
.venv/bin/ruff format --check benchmarks tests examples backend internal data comparator/script
.venv/bin/python examples/generate.py
git diff --exit-code -- examples
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python benchmarks/run.py --sizes 4096 --repeats 2
```

Open a focused pull request describing the observed problem, the change, verification and any compatibility impact. If you could only run part of the suite, list the checks you ran. The [CI workflow](.github/workflows/ci.yml) runs the full suite on Linux.

## 简体中文

建议先运行 [三个示例](README.md#三个可复现的场景)，再查阅 [Polygraphy 移植映射](docs/PORTING.md)。报告问题时，请提供最小的模拟输入、执行命令、预期结果、实际输出及 `moon version --all`。公开提交前请移除私有模型输出和凭据。

- 修改昇腾后端时先运行[无卡测试](docs/ASCEND.md#简体中文)。设备实测请记录 SoC、CANN 版本和精度模式。
- 模型运行库按需加载，原生资源由对应后端负责释放。修改第三方头文件时更新[来源记录](vendor/onnxruntime)，并运行[后端测试](docs/BACKENDS.md#简体中文)。
- PyTorch 和 TensorFlow 使用[独立测试环境](docs/FRAMEWORKS.md#简体中文)。修改解释器通信时应同时检查共享内存和套接字路径。
- 根包 `lib.mbt` 负责公共接口与错误兼容。数值规则、名称与形状检查放在 `comparator/`，格式解码放在 `json/`，原生文件索引放在 `json/reader/`，命令行文件和进程操作放在 `cmd/moontensorcheck/`。
- 使用 `moon fmt` 格式化，公开接口应说明参数含义、顺序及错误条件。使用 `moon info` 生成并检查 `.mbti`，同步更新中英文 README 和示例。
- 优先在 `*_test.mbt` 中验证公共行为，需要访问私有实现时使用 `*_wbtest.mbt`。修复问题时补回归测试。修改数值规则时加入手算用例和适用的上游对照，说明有意保留的差异，并保留上游许可声明。
- 优化性能时按[基准指南](benchmarks/README.md#简体中文)在同一台机器上比较改动前后的版本，记录输入规模、重复次数、耗时和可用的峰值内存。
- 修改 CUDA 数组或流时，先用 `bash tests/native/check_cuda.sh` 在 CPU 上检查延迟拷贝和回收，再做[实机对照](docs/CUDA.md#验证)。
- 运行 `bash tests/native/check.sh` 需要 C 和 C++17 编译器，覆盖原生缓冲区、工作进程通信和引擎文件读取，无需安装 CUDA SDK。
- 内存有限时，给 `moon test`、`moon build` 和 `moon check` 加 `-j 1`，可选 TensorRT 模块使用 `cmake --build target/trt --parallel 1`。各组测试串行执行，将 `TMPDIR` 指向磁盘上的私有临时目录。这样可以减少并发与临时文件的内存占用，单个进程的用量仍由工作负载决定。
- 可以先用 `moon test comparator` 或 `moon test json` 运行单包测试，再按[完整检查步骤](#full-checks)验证。样例生成脚本会重写仓库中的 JSON 文件。
- 每个 PR 聚焦一个问题，写明改动、兼容性影响、已运行的测试和未验证的部分。Linux CI 会执行全套检查。

# Benchmarking MoonTensorCheck and Polygraphy

[English](#english) · [简体中文](#简体中文)

## English

Install the [test dependencies](../tests/requirements.txt) in a Python 3.14 environment and run from the repository root. The driver builds a native release executable. Use the same machine, power settings, versions and CPU affinity for both runs.

```sh
python benchmarks/run.py --output target/before.json
# After changing the implementation
python benchmarks/run.py --baseline target/before.json --output target/after.json
```

- Use `--sizes 4096 --repeats 2` for a smoke test. The default measures 100,000 and 1,000,000 pairs seven times each after one warm-up. Use `--modes median quantile --skip-json` to focus on ordered statistics.
- Each worker uses one pair of float64 vectors with deterministic binary fractions. The driver checks the verdict and both errors before reporting timings. The elementwise rows compare diagnostic maxima. The other rows compare their decision statistics.
- In-memory timing starts after input construction. Default bounds are both 1e-5. The `strict` row sets both to zero to exercise mismatches. The quantile is 0.99. The NumPy comparator gets the candidate first to match the reference denominator. Polygraphy 0.53.6 computes additional summaries, including the median, in elementwise mode. These are timings of public APIs with different diagnostic work.
- `json+elemwise` includes reading the same warm files, decoding, and comparing. Python adapts the MoonTensorCheck schema with `json.load` and NumPy. This is a synthetic adapter workload. Neither timer includes process startup, imports, test data generation or printing.
- Times are medians in milliseconds. `Poly/MTC` divides Polygraphy's time by MoonTensorCheck's. Where GNU time is available on Linux, RSS is the peak for a fresh worker process in MiB, including inputs, interpreter, libraries, warm-up and all iterations. Elsewhere the table shows a dash.
- A `(check)` flag indicates a native median more than 20% above a matching baseline row. Repeat on an idle machine before investigating. CI checks numerical agreement only.

## 简体中文

在 Python 3.14 环境安装[测试依赖](../tests/requirements.txt)，从仓库根目录执行上面的两条命令，分别保存改动前后的数据。建议两次使用同一台机器、相同 CPU 亲和性、电源模式和工具链。加 `--sizes 4096 --repeats 2` 可快速验证，`--modes median quantile --skip-json` 只测中位数与分位数。

默认用 10 万、100 万对 float64 数值，预热 1 次、正式运行 7 次，取毫秒中位数。两边使用相同的二进制可精确表示的数据，并核对判定与两项误差。内存测试排除构造输入的时间。`strict` 使用零容差来覆盖大量超差的情况，其他模式两项容差均为 1e-5，分位点为 0.99。Polygraphy 0.53.6 在逐元素模式下也计算中位数等额外统计量，解读结果时需考虑两套 API 的工作量差异。

`json+elemwise` 从相同的缓存文件读取、解码并比较，Python 端用 `json.load` 与 NumPy 适配本项目格式。计时排除启动、导入依赖、生成数据和打印报告。Linux 上使用 GNU time 获取独立进程峰值 RSS，包含输入、运行时和库。表中的 `Poly/MTC` 是 Polygraphy 耗时除以 MoonTensorCheck 耗时。相对基线慢 20% 以上会提示复测，CI 仅检查数值一致性。

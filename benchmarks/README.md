# Benchmarking MoonTensorCheck and Polygraphy

[English](#english) · [Measurements / 实测结果](#measurements) · [简体中文](#简体中文)

## English

Install the [test dependencies](../tests/requirements.txt) in a Python 3.14 environment and run from the repository root. The driver builds a native release executable. Use the same machine, power settings, versions and CPU affinity for both runs.

```sh
python benchmarks/run.py --output target/before.json
# After changing the implementation
python benchmarks/run.py --baseline target/before.json --output target/after.json
```

- Use `--sizes 4096 --repeats 2` for a smoke test. The default measures 100,000 and 1,000,000 pairs seven times each after one warm-up. Use `--modes median quantile --skip-json` to focus on ordered statistics.
- Each worker uses one pair of float64 vectors with deterministic binary fractions. The driver checks the verdict and both errors or the selected scalar score before reporting timings. The elementwise rows compare diagnostic maxima. The other rows compare their decision statistics.
- In-memory timing starts after input construction. Default bounds are both 1e-5. The `strict` row sets both to zero to exercise mismatches. The quantile is 0.99. The NumPy error comparator gets the candidate first to match the reference denominator. Scalar metrics use reference first. Polygraphy 0.53.6 computes additional summaries, including the median, in elementwise mode. These are timings of public APIs with different diagnostic work.
- `json+elemwise` includes reading the same warm files, decoding, and comparing. Python adapts the MoonTensorCheck schema with `json.load` and NumPy. This is a synthetic adapter workload. Neither timer includes process startup, imports, test data generation or printing.
- Times are medians in milliseconds. `Poly/MTC` divides Polygraphy's time by MoonTensorCheck's. Where GNU time is available on Linux, RSS is the peak for a fresh worker process in MiB, including inputs, interpreter, libraries, warm-up and all iterations. Elsewhere the table shows a dash.
- A `(check)` flag indicates a native median more than 20% above a matching baseline row. Repeat on an idle machine before investigating. CI checks numerical agreement only.

### Measurements

One million float64 pairs on Linux x86-64, pinned to logical CPU 6 of an Intel Core i7-13700H. The native release builds used `moonc v1.0.0-rc3+59b6157b9`. The reference used Python 3.14.4, NumPy 2.5.5 and Polygraphy 0.53.6. Each median includes nine timed runs after one warm-up. The [CSV](measurements.csv) also covers 100,000 pairs and peak RSS.

| Workload | Before (ms) | After (ms) | Polygraphy (ms) | Before / after |
| --- | ---: | ---: | ---: | ---: |
| Elementwise | 3.581 | 3.442 | 65.966 | 1.04× |
| Elementwise, zero tolerances | 4.257 | 3.841 | 69.607 | 1.11× |
| Max | 7.515 | 3.447 | 61.195 | 2.18× |
| Mean | 10.805 | 8.241 | 60.595 | 1.31× |
| Median | 157.626 | 15.624 | 65.058 | 10.09× |
| Quantile, q = 0.99 | 157.483 | 7.839 | 65.412 | 20.09× |
| Read JSON and compare elementwise | 354.786 | 111.032 | 487.820 | 3.20× |

To reproduce this comparison, run the first command below at `923f533` and the second at `4b99c74`, using the same output directory. Pick a CPU allowed on your machine. The Polygraphy column uses the second run.

```sh
taskset -c 6 python benchmarks/run.py --repeats 9 --output target/before.json
taskset -c 6 python benchmarks/run.py --repeats 9 --baseline target/before.json --output target/after.json
```

The two JSON files total 35.05 MiB. Peak RSS fell from 111.3 to 82.2 MiB for reading and comparing them. Median and quantile select ranks in preallocated buffers. Max reuses the diagnostic pass, and mean keeps the eight float32 accumulators local. See the [porting guide](../docs/PORTING.md#json-decoding) for decoding and numerical details.

Treat the ratios as measurements of this workload. Data order, hardware, file formatting and the statistics computed by each API affect the results. The JSON row measures the Python adapter plus Polygraphy. It does not measure Polygraphy's native saved-results format.

### Output layout and bounded order statistics

The [six trials](comparison-trials.csv) rotate all three implementations through every order on CPU 6 of the same i7-13700H. Each process warms up once and times 11 full comparisons with resident float64 inputs. Each cell gives the median of the trial medians in **ms** and the median process peak RSS in **MiB**, including inputs and runtime. The driver checks sample counts, pass/fail decisions and the reported error pair for each statistic.

| Workload | v0.18 (ms / MiB) | v0.19 (ms / MiB) | Polygraphy 0.53.6 (ms / MiB) |
| --- | ---: | ---: | ---: |
| NCHW → NHWC, 3 × 256 × 256 | 2.012 / 8.1 | 1.028 / 6.7 | 13.061 / 48.6 |
| NCHW → NHWC, 3 × 512 × 512 | 8.128 / 21.6 | 4.112 / 15.7 | 46.331 / 89.6 |
| Elementwise, 1M | 3.452 / 18.9 | 3.456 / 18.9 | 73.044 / 95.4 |
| Elementwise, 1M, strict | 3.857 / 18.9 | 3.854 / 19.0 | 72.313 / 95.4 |
| Maximum, 1M | 3.452 / 18.9 | 3.455 / 18.9 | 64.967 / 87.2 |
| Mean, 1M | 8.730 / 19.0 | 7.502 / 19.0 | 61.831 / 87.2 |
| Median, 1M | 15.922 / 34.0 | 7.958 / 20.0 | 61.304 / 87.3 |
| 99th percentile, 1M | 7.883 / 34.2 | 7.864 / 19.9 | 69.886 / 87.3 |

The old layout path uses an explicit name mapping and `coerce_inputs` with permutation `[0, 2, 3, 1]`. The new path reads the actual tensor in reference order with [automatic matching](../docs/MATCHING.md#english). Polygraphy uses `SimpleCompareFunc(check_shapes=False)`. Layout and strict comparisons use zero tolerance. The rest use `atol=rtol=1e-5`. These results cover comparison only. Ranking and perceptual scoring can still allocate a transposed tensor.

Above 65,536 entries, exact median and quantile selection can make additional passes to keep candidate storage bounded. At [4,194,304 entries](comparison-scale.csv), three trials of three repeats gave median peak RSS of 68.7 MiB for both statistics, down from 131.5 MiB (Polygraphy 261.8 MiB). Speed is input and load dependent. In an [earlier run with concurrent GPU work](comparison-busy.csv), the 1M 99th percentile took 13.332 ms versus 11.142 ms in v0.18.

To reproduce from the repository root with Python dependencies installed, choose an available CPU and use a fresh output file. The temporary checkout adds the same layout fixture to the older benchmark.

```sh
base=$(mktemp -d)
git clone --local --no-hardlinks . "$base/before"
git -C "$base/before" switch --detach a914320
cp benchmarks/layout.mbt "$base/before/benchmarks/"
(
  cd "$base/before" || exit
  sed -i '/^  let mode = args\[2\]$/a\  if mode == "layout-manual" \&\& args.length() == 3 { return run_layout(n, repeats) }' benchmarks/main.mbt
  moon fmt benchmarks
  moon build benchmarks --release --deny-warn -j 1
)
moon build benchmarks --release --deny-warn -j 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
old="$base/before/_build/native/release/build/benchmarks/benchmarks.exe"
taskset -c 6 python benchmarks/compare_trials.py --baseline "$old" --trials 6 --repeats 11 --output "$base/comparison.csv"
taskset -c 6 python benchmarks/compare_trials.py --baseline "$old" --trials 3 --repeats 3 --modes median quantile --sizes 4194304 --output "$base/scale.csv"
```

### Scalar metrics

The same machine and toolchain measured one million pairs with `--sizes 1000000 --repeats 13 --modes l2 cosine psnr snr --skip-json`. The measurements include the public comparison API. Each MoonBit metric accumulates its products in one pass without allocating full-size temporary arrays.

| Metric | MoonTensorCheck ms | Polygraphy ms | MoonTensorCheck MiB | Polygraphy MiB |
| --- | ---: | ---: | ---: | ---: |
| L2 | 0.588 | 4.169 | 18.3 | 62.6 |
| Cosine | 0.816 | 2.606 | 18.3 | 55.0 |
| PSNR | 0.728 | 6.365 | 18.3 | 62.7 |
| SNR | 0.714 | 4.826 | 18.2 | 62.5 |

### Top-K

Use `--modes topk --skip-json --sizes 1000000 --repeats 9` to take the top ten indices of the reference vector. The driver checks the entire index list against Polygraphy. Both workers also allocate the unused candidate outside the timer to keep their input setup consistent with other cases. On the same CPU, one warm-up followed by nine samples gave medians of 0.940 ms for MoonTensorCheck and 40.290 ms for Polygraphy. Polygraphy's NumPy implementation performs a full stable sort. MoonTensorCheck maintains a heap of ten positions.

### Multiple iterations

`--modes runs --skip-json --sizes 1000000 --repeats 9` compares two runners across three in-memory iterations using mean L2 as the verdict. Both workers reuse the same two input buffers, with a perfect match in the middle iteration. On the same machine and logical CPU the medians were 1.693 ms and 165.481 ms respectively for MoonTensorCheck and Polygraphy. This includes each public API’s orchestration and diagnostic work. The single-vector L2 row above isolates the algorithm more closely.

### NumPy files

Run `--files-only --formats npy npz compressed --sizes 1000000 --repeats 7` on the same core. This includes loading two warm float64 arrays and comparing elementwise. The Python worker uses `numpy.load` and Polygraphy. Medians are milliseconds and peak process memory is in MiB. Compressed results depend on the data and decompressor.

| Format | MoonTensorCheck ms | Polygraphy ms | MoonTensorCheck MiB | Polygraphy MiB |
| --- | ---: | ---: | ---: | ---: |
| NPY | 10.547 | 86.125 | 26.2 | 95.9 |
| Stored NPZ | 18.501 | 78.270 | 49.2 | 95.8 |
| DEFLATE NPZ | 112.455 | 136.083 | 39.0 | 96.1 |

### Saved Polygraphy results

Use `--files-only --formats polygraphy --sizes 1000000 --repeats 7` to write one NumPy-backed RunResults file with two runners and a single shared sample. Both workers read the same file from a warm filesystem cache and compare the two arrays. On logical CPU 6 the native byte path took 27.465 ms and 46.5 MiB peak RSS. The standard MoonBit JSON and Base64 path originally took 177.883 ms and 128.0 MiB. The Polygraphy reader and comparator took 124.788 ms and 90.6 MiB in the final run.

### Iteration directories

Build the current CLI with `moon build --release -j 1`. To compare it with v0.26, set `BASELINE` to that version's native release executable and run the following commands on Linux with GNU time. Omit `--baseline "$BASELINE"` to measure only the current CLI and Polygraphy.

```sh
for n in 16 64
do
  taskset -c 6 python benchmarks/streaming.py --size 100000 --count "$n" --repeats 6 --baseline "$BASELINE" --csv "trial-$n.csv"
done
```

Each iteration holds two float64 arrays of 100,000 elements. One element differs on every other iteration. All three tools agreed on the verdict and the average L2 of `1.9073486328125e-06`. Both native versions also returned identical full reports across layouts and trials. The benchmark rotates the six jobs through each position in the execution order. Raw measurements cover [16 iterations](streaming-16.csv) and [64 iterations](streaming-64.csv).

Each cell shows **median peak RSS (MiB) / median wall time (ms)** in six fresh processes, including startup, imports, input parsing, comparison and result serialization. The test used an i7-13700H on Linux x86-64, logical CPU 6, moonc `v1.0.0-rc3+59b6157b9`, Python 3.14.4, NumPy 2.5.5 and Polygraphy 0.53.6.

| Iterations | Layout | v0.26 | v0.27 | Polygraphy |
| ---: | --- | ---: | ---: | ---: |
| 16 | One file | 62.9 / 65.658 | 10.7 / 42.584 | 97.9 / 266.623 |
| 16 | Directory | 9.2 / 37.569 | 10.3 / 36.845 | 46.1 / 254.673 |
| 64 | One file | 234.9 / 236.721 | 10.6 / 166.210 | 293.3 / 830.346 |
| 64 | Directory | 9.4 / 143.050 | 10.7 / 142.928 | 46.2 / 706.920 |

The main gain came from [indexing a single large file](../docs/INDEXED_RUNS.md). Directory times were similar and peak RSS increased by 1.1–1.3 MiB here. Memory still depends on the largest aligned batch, the index and the retained diagnostics.

### Input lists

Use `--inputs` to inspect **every** input. The [same setup](#iteration-directories) applies, with `BASELINE` pointing to v0.28. These measurements used the same host, CPU and toolchain. The two layouts contain the same ordered NumPy-backed feed dictionaries generated with Polygraphy. Input `i` holds the 100,000 float64 numbers from `i` to `i + 99999`.

```sh
for n in 16 64
do
  taskset -c 6 python benchmarks/streaming.py --inputs --size 100000 --count "$n" --repeats 6 --baseline "$BASELINE" --csv "feeds-$n.csv"
done
```

MoonTensorCheck runs `inspect data PATH --all --json`. The reference iterates Polygraphy's `StreamingDataLoader` and computes the same numeric summaries with NumPy, without retaining earlier arrays in a separate list. All jobs check each iteration's index, dtype, shape, finite count, minimum, maximum and mean against the generated values. The native reports must also match across layouts, versions and trials.

Each cell reports **median peak RSS (MiB) / median wall time (ms)** across six fresh processes, including imports. Raw trials cover [16 iterations](inputs-16.csv) and [64 iterations](inputs-64.csv).

| Iterations | Layout | v0.28 | v0.29 | Polygraphy + NumPy |
| ---: | --- | ---: | ---: | ---: |
| 16 | One file | 99.4 / 172.904 | 8.6 / 28.360 | 65.7 / 151.683 |
| 16 | Directory | 10.1 / 139.577 | 8.6 / 25.188 | 39.2 / 143.335 |
| 64 | One file | 330.7 / 692.140 | 7.9 / 109.185 | 163.3 / 312.433 |
| 64 | Directory | 10.2 / 552.596 | 7.6 / 96.704 | 39.3 / 272.817 |

The [input index](../docs/INDEXED_RUNS.md#replay-a-single-file-of-inputs) avoids keeping a full file of decoded feeds. Both layouts also benefit from decoding NumPy payloads directly from bytes. Peak RSS still varies with allocator behavior, active batch size and the requested report. These timings cover saved input inspection only.

### Multiple criteria

[One replay with four criteria](../docs/MULTI_COMPARE.md#english) evaluates L2, cosine similarity, PSNR and SNR for each sample. The [benchmark](multiple.py) uses a single Polygraphy run file with two runners, each returning one 100,000-element float64 vector per iteration. The candidate changes the first element by 1/16, 1/8, 1/4 or 1/2 in rotation. Every grouped report must equal its four separate native reports. Each output score and verdict is also checked against Polygraphy 0.53.6.

```sh
for n in 16 64
do
  taskset -c 6 python benchmarks/multiple.py --size 100000 --count "$n" --repeats 6 --csv "four-$n.csv"
done
```

Using the [same host and CPU](#iteration-directories), each cell shows **median peak RSS (MiB) / median wall time (ms)** across six rotating trials. The separate column sums the durations of four sequential CLI processes and takes their largest RSS within each trial. The grouped and Polygraphy columns each use a single process. Raw trials cover [16 iterations](multiple-16.csv) and [64 iterations](multiple-64.csv).

| Iterations | Four separate commands | One grouped command | Polygraphy |
| ---: | ---: | ---: | ---: |
| 16 | 10.6 / 183.933 | 10.6 / 47.447 | 98.1 / 301.627 |
| 64 | 10.7 / 695.453 | 10.8 / 182.719 | 293.6 / 874.006 |

These measurements include process startup, imports, reading, comparison and writing JSON to stdout. The native commands emit full diagnostics and the Python reference emits the scores and verdicts. All measurements exclude generating the file, validating the reports and running a model. Reusing the same decoded outputs avoids reading the file four times. Each comparison still computes its own scores.

#### Independent runner files

Append `--split-runners` to the command above and choose a new CSV path. The v0.32 CLI uses [`run --load-outputs`](../docs/WORKFLOWS.md#compare-separate-result-files) to align two separate files. The Polygraphy process passes a list of two `RunResults.load` objects to `Comparator.compare_accuracy`. The fixture, score validation and trial rotation stay the same. Values are median peak RSS (MiB) / median wall time (ms).

| Iterations | Four separate commands | One grouped command | Polygraphy |
| ---: | ---: | ---: | ---: |
| [16](columns-16.csv) | 10.4 / 174.501 | 10.1 / 46.730 | 80.7 / 289.017 |
| [64](columns-64.csv) | 10.1 / 654.638 | 10.2 / 177.305 | 214.8 / 847.050 |

These results describe this two-file workload. Each additional source can hold a batch in memory, and retained diagnostics grow with the number of comparisons and samples.

#### Validation with four criteria

Two files each contain one runner. Joint evaluation reads each sample once, checks for NaN and infinity, then computes L2, cosine similarity, PSNR and SNR. The two-pass baseline runs validation first and all four criteria together in a second process. Polygraphy loads each file once, then calls `Comparator.validate` and `Comparator.compare_accuracy`. The harness checks every native validation record, compares the full native reports and verifies every score and decision against Polygraphy 0.53.6.

| Iterations × elements per runner | Two passes | Joint | Polygraphy |
| --- | ---: | ---: | ---: |
| [4 × 8,192](joint-4.csv) | 7.3 / 13.252 | 7.3 / 6.602 | 36.1 / 118.573 |
| [16 × 100,000](joint-16.csv) | 10.2 / 96.727 | 10.3 / 48.173 | 80.6 / 338.022 |
| [64 × 100,000](joint-64.csv) | 10.4 / 348.605 | 10.3 / 183.945 | 214.7 / 1057.381 |

Cells show median peak RSS in MiB and median wall time in ms across six rotating trials on CPU 6 of an i7-13700H. Use the larger time series to estimate throughput. Startup and scheduling dominate the small case. The two-pass column sums wall times and uses the higher RSS per trial. As above, timing includes startup and I/O. No model runs. The Python worker prints compact scores, while the native CLI prints full diagnostics.

```sh
moon build --release -j 1
taskset -c 6 python benchmarks/multiple.py --size 100000 --count 64 --repeats 6 --split-runners --validate --csv target/joint.csv
```

#### Error plot overhead

Run `python benchmarks/plots.py --sides 128 512 1024 --repeats 3` after a release build on Linux. The driver alternates fresh CLI processes with plotting off and with [both SVG plots](../docs/ERROR_PLOTS.md#english) enabled. The timer includes reading two dense float64 NPY files, comparing them, writing any SVGs and capturing the report. The first trial is a warm-up. Each row reports median elapsed milliseconds, maximum child RSS in KiB and total SVG bytes.

A planted error of 0.25 in the last element passes at the absolute tolerance boundary. Each run must return the same report and preserve this maximum in both plots. The driver also checks every element contributes to a bin and the number of bins stays bounded. Reading the input tensors still needs memory proportional to their size.

#### Finite-value scan

The [in-memory harness](main.mbt) measures one float64 output on one runner and checks the full value count. The Python worker calls `Comparator.validate` with both checks on. Each worker constructs one vector before timing. These results include the diagnostics each library normally computes. Polygraphy also computes output statistics. Rows show median peak RSS (MiB) and median time (ms) across [six rotated trials](validation.csv), with one warm-up and 13 measurements per process.

| Elements | Before | After | Polygraphy |
| ---: | ---: | ---: | ---: |
| 100,000 | 4.5 / 0.115 | 4.2 / 0.074 | 36.4 / 3.142 |
| 1,000,000 | 11.3 / 1.068 | 11.2 / 0.719 | 57.0 / 27.479 |

The [validator](../comparator/validate.mbt) uses one ordered comparison for finite values. Only exceptions need a second check to distinguish NaN from infinity. Time fell by 33% for one million finite values. This workload contains no invalid values. [Boundary tests](../ecosystem_test.mbt) separately cover counts and coordinates for mixed arrays.

To reproduce the baseline, compile the same benchmark with the validator from v0.35 in a temporary checkout. Use a new CSV path.

```sh
base=$(mktemp -d)
git archive HEAD | tar -x -C "$base"
git show 89900b3:comparator/validate.mbt > "$base/comparator/validate.mbt"
(cd "$base" && moon build --release -j 1 benchmarks)
moon build --release -j 1 benchmarks
old="$base/_build/native/release/build/benchmarks/benchmarks.exe"
taskset -c 6 python benchmarks/compare_trials.py --modes validate --sizes 100000 1000000 --trials 6 --repeats 13 --baseline "$old" --output "$base/validation.csv"
```

### Static and sampled shapes

Use the [ONNX Runtime environment](../docs/BACKENDS.md#english) and a release build of the CLI. The [driver](shape_inference.py) ends a chain of Neg operators with NonZero. The static pass keeps the batch symbolic and leaves the number of matches open. Whole-graph and cut-point probes share one sample with five matches. Each export must pass ONNX checker and return the expected matrix of coordinates on CPU.

```sh
python benchmarks/shape_inference.py --depths 4 64 --repeats 4
```

Numbers are median milliseconds after warming each CLI once and alternating launch order. Timing includes process startup, Python imports when needed, inference and model I/O. Validation runs separately. These small models measure command latency, including setup costs.

### Partitioned constant folding

Use the [ONNX Runtime setup](../docs/BACKENDS.md#english) with the native CLI built. Each graph has independent constant Add nodes feeding dynamic Add nodes. The timed interval includes process startup, loading, one folding pass and saving. The driver alternates the two CLIs after a warm-up and reports medians. It checks every saved graph with ONNX checker and verifies every output against NumPy on CPU outside the timed interval.

```sh
python benchmarks/fold_partitions.py --branches 2 8 --repeats 3
```

### Python output callbacks

```sh
python benchmarks/output_scripts.py --cycles 1 10 --repeats 4
python benchmarks/output_scripts.py --scores --cycles 1 10 --repeats 4
```

With `--scores`, the callbacks save L2 measurements and compare averages. The benchmark checks each threshold and compares all saved confidence differences between the two CLIs.

Each cycle replays the same 11 [A3 MNIST samples](../examples/ascend/mnist-a3-9382.json) against the CPU reference. Both CLIs read identical Polygraphy JSON, apply the same [two Python callbacks](../examples/ascend/mnist_outputs.py) and save an accuracy report. The benchmark alternates execution order, discards the first trial per CLI and prints median milliseconds. It includes process startup and file I/O. Data generation, verification and model inference are outside the timing. Every saved row must pass the digit and confidence checks.

### Synthetic input generation

`python benchmarks/run.py --modes generate --skip-json --sizes 1000000 --repeats 13` measures generating one float64 input from seed 1. Metadata construction is outside the timer. Seventeen sampled values must match exactly. The [differential tests](../tests/test_loader.py) compare entire arrays across dtypes and seeds.

In four interleaved runs of 13 measured iterations per implementation on CPU 6, the medians were 7.901 ms for the first implementation, 5.667 ms after optimizing the generator and 6.504 ms for Polygraphy. The optimized sampler separates the two state update regions and draws two words together for doubles within one block. Input values and consumption order are unchanged. Peak RSS in the benchmark workers was 10.9 MiB and 54.2 MiB respectively for the optimized and upstream implementations.

### ONNX test directory conversion

Build the native release CLI and install the [ONNX test dependencies](../tests/backends/requirements.txt) and GNU time. [The driver](onnx_cases.py) imports and exports test directories without loading a model. Each case contains one FP32 input and one FP32 reference of the same length. After each round trip ONNX reads both restored TensorProtos and compares them to the originals. Generation, verification and cleanup are outside the timings.

```sh
taskset -c 6 python benchmarks/onnx_cases.py --size 32768 --counts 4 64 --repeats 3
```

[Recorded results](onnx-cases.csv) on Linux x86-64, Intel Core i7-13700H, logical CPU 6. The two JSON formats use the same MoonTensorCheck executable. Each command starts a new process. Times are medians after one warm-up. Peak RSS is the maximum for that command over the three measured trials. Filesystem cache and interpreter memory can affect overall host usage.

| Format | Cases | Raw data | Import ms | Export ms | Import peak KiB | Export peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 4 | 1 MiB | 55.950 | 35.916 | 9,800 | 9,744 |
| Native | 64 | 16 MiB | 863.010 | 518.060 | 9,804 | 9,892 |
| Polygraphy | 4 | 1 MiB | 37.917 | 19.922 | 8,152 | 7,380 |
| Polygraphy | 64 | 16 MiB | 519.328 | 341.734 | 7,508 | 7,620 |

The CLI held each measured peak below 10 MiB with fixed-size tensors. Larger individual tensors and optional model validation need more memory. The importer also tracks filenames and iteration mappings across the suite. See the [exchange guide](../docs/TENSORPROTO.md#import-a-model-test-directory).

### ONNX Runtime CPU inference

Follow [backend setup](../docs/BACKENDS.md#english), build in release mode and run `taskset -c 6 python benchmarks/runner.py --repeats 101` on a Linux host with core 6 available. The table shows the median of three process medians in microseconds. This run used ONNX Runtime 1.32.0 with one intra-op thread, Polygraphy 0.53.6, five warm-ups and an FP32 Relu, Add and row sum model. Each call includes validation, execution and materializing outputs. The script also reports the narrower session time and checks selected values and the sum. It excludes model loading and feed preparation.

| Elements | MoonBit Runner | MoonBit PackedSession | Polygraphy OnnxrtRunner |
| ---: | ---: | ---: | ---: |
| 256 | 3.947 | 3.672 | 78.747 |
| 65,536 | 67.758 | 27.500 | 109.612 |
| 1,000,000 | 1,478.164 | 640.694 | 614.604 |

The general runner converts between comparison doubles and FP32 each time. PackedSession starts with typed bytes and preserves the output dtype. For a million elements the pre-optimization byte writer path took 4,614 µs in a 51-repeat sample. Native float conversion removed two intermediate buffers. Large typed arrays remain faster in Polygraphy on this workload. Small, lightweight graphs primarily expose call overhead. These timings depend on the graph, provider, host and memory traffic.

### Direct TensorRT inference

Prepare the [optional SDK module](../docs/TENSORRT.md#english) and run `python benchmarks/runner.py --backend trt --repeats 51`. The script builds one FP32 engine per size, runs the same plan in every implementation, warms up five times and checks 17 values and the row sum. The [measurements](tensorrt.csv) are end-to-end medians in microseconds across three trials on a GeForce RTX 4060 Laptop GPU, TensorRT 10.16.1.11, CUDA 13 and Polygraphy 0.53.6. Engine construction, activation and initial input generation are excluded. `run_us` includes staging, copies and synchronization in the native TensorRT session. Compare wall times across implementations because nested timer boundaries differ.

| Elements | Original runner | Runner | PackedSession | Polygraphy TrtRunner |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 16.550 | 14.517 | 14.065 | 390.084 |
| 65,536 | 316.214 | 109.982 | 96.385 | 480.793 |
| 1,000,000 | 4,955.228 | 1,069.789 | 984.328 | 1,271.048 |

The original local prototype used generic byte serialization. The optimized runner converts FP32 directly in pinned memory. Device buffers of at least 1 MiB transfer in 256 KiB blocks so CPU work overlaps with DMA. The packed API avoids conversion and returns owned bytes. Both native paths check all elements in separate [large-output tests](../tests/accelerators). This small graph measures binding, conversion and transfer costs. Results vary with GPU contention, model and driver.

### Engine loading

[Raw trials](engine-io.csv) compare fresh processes on the same GeForce RTX 4060 Laptop GPU, Linux x86-64, TensorRT 10.16.1.11, CUDA 13 and Polygraphy 0.53.6. Each cell gives the median wall time in **ms** and median peak process RSS in **MiB**. For each weight size the [driver](engine_io.py) builds one FP32 Add plan, tries all six loader orders, checks input and output names, and excludes fixture generation and building. Time includes startup, library initialization, deserialization, metadata inspection and shutdown. Polygraphy includes the Python interpreter.

| Weights (MiB) | Buffered CLI | Streaming CLI | Polygraphy EngineFromPath |
| ---: | ---: | ---: | ---: |
| 1 | 197.8 / 512.8 | 202.3 / 511.6 | 277.4 / 496.8 |
| 16 | 296.8 / 528.5 | 284.3 / 529.4 | 397.4 / 514.2 |
| 32 | 298.4 / 529.4 | 252.3 / 520.6 | 353.0 / 504.8 |
| 64 | 384.4 / 551.8 | 364.5 / 529.6 | 444.0 / 540.6 |

At 64 MiB the streamed reader lowered peak RSS by 22.2 MiB versus the previous module. At 1 and 16 MiB the difference was under 1.3 MiB. The SDK requested five seeks and all weight bytes went to device memory through two 512 KiB windows. `staging_bytes` measures only these windows. CUDA and TensorRT also allocate memory, and Linux counts resident shared libraries in `ru_maxrss`. Timing ranges overlap. The measured 1 MiB case was slightly slower than the buffered CLI.

With the [optional GPU environment](../docs/TENSORRT.md#english), run `moon build --release -j 1` and `python benchmarks/engine_io.py`. To reproduce the previous buffered path from `b6c3070`, point `--baseline-bridge` to its ABI 4 module. The same current CLI loads both builds. Run the following in a checkout that contains that commit, after building the current module and setting `MTC_TRT_BRIDGE`. Use empty output paths.

```sh
git worktree add --detach target/reader-baseline b6c3070
cmake -S target/reader-baseline/backend/trt/native -B target/reader-bridge -DCMAKE_BUILD_TYPE=Release
cmake --build target/reader-bridge --parallel 1
python benchmarks/engine_io.py --weight-mib 1 16 32 64 --trials 6 --baseline-bridge "$PWD/target/reader-bridge/libmtc_trt.so" --output target/engine-io.csv
```

### TensorRT context memory

Follow the [weight streaming example](../docs/TRT_MEMORY.md#measure-a-small-engine). Build a second plan named `target/memory/fixed.engine` by repeating its conversion command without `--preview-features runtime_activation_resize_10_10`. Keep the same profile, workspace limit and builder optimization level. Run the two checks separately with the [GPU test dependencies](../tests/accelerators/requirements.txt).

```sh
python benchmarks/trt_memory.py target/memory/stream.engine --output target/memory/resized.csv
python benchmarks/trt_memory.py target/memory/fixed.engine --output target/memory/fixed.csv
```

The [resized](trt-memory-resized.csv) and [default](trt-memory-fixed.csv) plans use the same two FP32 projections on an RTX 4060 Laptop GPU with TensorRT 10.16.1.11. The driver checks every element and byte count against Polygraphy 0.53.6. Each strategy runs four batches in one context with a 50% weight budget. These are SDK context sizes including streaming scratch space. The counters exclude weights, inputs, outputs and process RAM.

| Batch in order | Static or profile (bytes) | Runtime with default previews (bytes) | Runtime with resizing, required / reserved (bytes) |
| ---: | ---: | ---: | ---: |
| 1 | 164,352 | 164,352 | 132,096 / 132,096 |
| 8 | 164,352 | 164,352 | 135,680 / 135,680 |
| 64 | 164,352 | 164,352 | 164,352 / 164,352 |
| 1 | 164,352 | 164,352 | 132,096 / 164,352 |

The first batch requested 19.6% fewer bytes with resizing. After batch 64 the session kept its capacity for the remaining batch. The four-batch peak was unchanged. The 65,664-byte resident weight budget still required 131,584 bytes of streaming scratch space on this tiny model. Measure both before trading host memory for a smaller resident budget.

### TensorRT channel packing

[Reproduce the CPU comparison](trt_layout.py) after installing [the comparison dependencies](../tests/requirements.txt). Use a C++17 compiler and an available logical CPU. This check needs no GPU or TensorRT installation.

```sh
taskset --cpu-list 6 python benchmarks/trt_layout.py --trials 5 --repeats 51
```

The [five trials](trt-layout.csv) ran on CPU 6 of an i7-13700H with GCC 15.2 at `-O3`, Python 3.14.4, NumPy 2.5.5 and Polygraphy 0.53.6. Inputs are contiguous FP16 buffers of shape `[2,C,89,113]`. Each time is the median of five medians in microseconds. Within a trial, 51 repetitions alternate task order after one warm-up. Successive trials reverse the case order. Every row checks the packed bytes against Polygraphy, including zero padding, and the unpacked bytes against the original bit patterns.

| C | Vector lanes | Native pack (µs) | Native unpack (µs) | Polygraphy pack (µs) |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 2 | 39.35 | 42.38 | 167.86 |
| 3 | 16 | 29.19 | 42.05 | 168.29 |
| 16 | 16 | 67.67 | 132.44 | 106.83 |
| 33 | 16 | 209.25 | 283.20 | 439.49 |
| 32 | 32 | 131.14 | 263.20 | 165.70 |
| 35 | 32 | 223.88 | 312.88 | 1593.45 |

The native harness calls the [production layout code](../backend/trt/native/layout.hpp) through ctypes with a preallocated destination, processing up to 256 KiB at a time. For verification, the harness keeps a complete physical buffer. The [runtime](../docs/TRT_IO.md#run-channel-layouts) streams through two 256 KiB blocks. Polygraphy's `convert_linear_to_vectorized_format` uses a shape and vector descriptor, then NumPy materializes its transpose as a contiguous buffer. Times include this allocation. The comparison covers host layout conversion only. It excludes PCIe transfers, inference and automatic format selection. The vector sizes exercise the helper's arithmetic without assuming that every FP16 combination can run on a particular GPU.

### TensorRT-RTX

Set up [TensorRT-RTX](../docs/RTX.md#english) and select the RTX bindings for the upstream runner with `POLYGRAPHY_USE_TENSORRT_RTX=1`. Run `taskset -c 6,8 python benchmarks/runner.py --backend rtx --repeats 71` on the same machine, adjusting CPU affinity as needed. Each process builds a shared FP32 plan per size, warms up each runner five times and verifies 17 samples and the row sum. The [three trials](rtx.csv) use an i7-13700H, GeForce RTX 4060 Laptop GPU, TensorRT-RTX 1.8.2.18 and Polygraphy 0.53.6. Wall times below are medians of the three per-process medians in microseconds. They include validation, process communication, computation and owned host outputs. Model loading and activation are excluded.

| Elements | Original runner | Original packed | Runner | PackedSession | Polygraphy TrtRunner |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 93.758 | 92.737 | 98.698 | 98.550 | 405.705 |
| 65,536 | 207.890 | 195.916 | 154.991 | 143.939 | 478.452 |
| 1,000,000 | 3,068.564 | 2,089.194 | 2,166.728 | 1,592.162 | 1,221.669 |

The original worker copied device results into separate NumPy buffers before filling shared memory. The optimized path writes eligible outputs to the existing mapping and registers up to 4 MiB in each direction for CUDA transfers. Tiny inputs show a small overhead. Larger inputs benefit, but the packed million-element run still takes about 30% longer than Polygraphy. The [device checks](../tests/rtx/check_shapes.py) compare every element across three outputs with shared memory enabled and disabled.

### CUDA copies

The [CUDA package](../docs/CUDA.md#english) benchmark measures a host-to-device upload followed by a download to a new host tensor. The stream case includes waiting for completion. Device allocation, imports, three warm-ups and byte-for-byte checks are outside the timer. Each tool runs in its own process, one at a time. The [CSV](cuda-copy.csv) records the medians of 51 round trips. The table shows medians across six trials with reversed order on alternate trials, in microseconds.

| Payload | Sync | Polygraphy sync | Original stream | Stream | Polygraphy stream |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 KiB | 6.34 | 48.26 | 629.83 | 6.01 | 48.48 |
| 128 KiB | 40.86 | 74.12 | 685.01 | 48.95 | 74.24 |
| 256 KiB | 80.97 | 103.73 | 746.28 | 84.05 | 105.11 |
| 512 KiB | 166.26 | 196.76 | 857.01 | 157.68 | 195.95 |
| 1 MiB | 325.41 | 353.22 | 1,052.83 | 327.58 | 356.01 |
| 4 MiB | 963.56 | 1,635.66 | 3,833.05 | 964.77 | 1,525.36 |

On an i7-13700H and RTX 4060 Laptop GPU, the initial implementation at `1adb59e` allocated and released pinned memory for every stream copy. Reusing a bounded buffer and completion event cut the 1 KiB median from 630 to 6 µs. The synchronous path changed by less than 2% at these sizes. The data covers this host, CUDA runtime 13.3, driver API 13.5 and Polygraphy 0.53.6. It does not measure inference or overlap with other GPU work.

In the [first trial series](cuda-first.csv) the default was 1 MiB per direction. At 1 MiB, MoonTensorCheck took 361.7 µs and Polygraphy took 353.9 µs. The [staging comparison](cuda-staging.csv) tested each size with a fitting cache and with pinning disabled. Pinned storage helped at 1, 16 and 512 KiB. Ordinary host buffers were faster at 64, 128 and 256 KiB, and from 1 through 4 MiB. The default uses the largest tested size that benefited, 512 KiB per direction. For workloads with many streams, set `pinned_limit=0` to avoid retaining a cache.

Set up the [accelerator environment](../docs/TENSORRT.md#english) with the same runtime on both sides. Use an available CPU instead of 6 if needed. The ordinary run needs only `moon build benchmarks --release` and `python benchmarks/cuda_copy.py`. To include the original implementation, build it with the same toolchain.

```bash
git worktree add --detach target/cuda-before 1adb59e
(cd target/cuda-before && moon build -j 1 benchmarks --release --deny-warn)
moon build -j 1 benchmarks --release --deny-warn
before=target/cuda-before/_build/native/release/build/benchmarks/benchmarks.exe
taskset -c 6 python benchmarks/cuda_copy.py --bytes 1024 131072 262144 524288 1048576 4194304 --trials 6 --repeats 51 --baseline "$before"
taskset -c 6 python benchmarks/cuda_copy.py --bytes 1024 16384 65536 131072 262144 524288 1048576 2097152 4194304 --trials 6 --repeats 51 --compare-staging
taskset -c 6 python benchmarks/cuda_copy.py --bytes 1024 262144 1048576 4194304 --trials 6 --repeats 51 --pinned-limit 1048576 --baseline "$before"
git worktree remove target/cuda-before
```

### TensorRT Python plugins

Set up the [optional extension and SDK](../docs/PYTHON_PLUGINS.md#english) and review the bundled copy plugin. Run the following loop three times on an idle GPU. Adjust the CPU affinity for your host. The command executes the trusted plugin in both clients.

```sh
for n in 256 65536 1000000; do
  taskset -c 6,8 python benchmarks/runner.py --backend trt-python --allow-python --sizes "$n" --repeats 51
done
```

Each run uses a shared FP32 engine with a Python device copy before the original network. Five warm-ups precede 51 timed calls. All three paths agree on 17 samples and the row sum. The table shows the median of the [three trial medians](trt-python.csv) in microseconds, including process communication and materializing outputs, excluding engine construction and activation. Hardware and software were an i7-13700H, RTX 4060 Laptop GPU, TensorRT 10.16.1.11 and Polygraphy 0.53.6. Polygraphy was remeasured in each phase.

| Elements | Staged runner | Staged packed | First Polygraphy | Direct runner | Direct packed | Second Polygraphy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 155.653 | 145.487 | 514.688 | 152.039 | 148.495 | 494.189 |
| 65,536 | 244.282 | 237.410 | 567.375 | 250.887 | 254.546 | 563.472 |
| 1,000,000 | 2,696.564 | 2,391.485 | 1,335.506 | 1,995.764 | 1,834.793 | 1,296.666 |

The staged worker copied tensors through separate pinned host allocations for each port. The direct path reuses the existing mapping for transfers of at least 256 KiB, registering up to 4 MiB in each direction when supported. For a million elements, the runner took 26% less time and the packed session took 23% less. The packed session still took 42% longer than Polygraphy at that size. Both smaller cases remained faster than Polygraphy, though the packed session took about 7% longer than before at 65,536 elements. The [GPU tests](../tests/accelerators/test_python_plugins.py) verify full outputs across the transfer threshold and empty results.

### Plugin reference normalization

Use `taskset -c 6 python benchmarks/runner.py --backend pluginref --repeats 51` in the [backend test environment](../tests/backends/requirements.txt). The model maps FP32 input of shape `[1, 1, N]` through InstanceNormalization and MeanVarianceNormalization. Both runners warm up five times. The driver compares 17 samples and the output mean outside the timer. [Full-array tests](../tests/backends/test_pluginref.py) also cover arbitrary axes and uneven tails.

The table shows median `Runner.infer` time in microseconds across [five runs](pluginref.csv) on logical CPU 6 of the same i7-13700H. The Linux native build uses a vectorized FP32 loop for regular groups and accumulates in double precision. The MoonBit path covers other layouts and platforms. Large inputs still pay for reading and writing MoonTensorCheck's double-precision tensor storage.

| Elements | MoonTensorCheck (µs) | Polygraphy (µs) |
| ---: | ---: | ---: |
| 256 | 3.103 | 87.839 |
| 65,536 | 178.155 | 248.309 |
| 1,000,000 | 3,138.744 | 2,923.065 |

### Framework runners

Use the [framework setup](../docs/FRAMEWORKS.md#english) and run `taskset -c 6 python benchmarks/frameworks.py --backend tf --repeats 51`. Repeat with `pyt` and with `pyt-cuda` in a CUDA-enabled environment. The [raw results](frameworks.csv) come from three process medians, five warm-ups each, an i7-13700H, one CPU thread, an RTX 4060 Laptop GPU and Python 3.12.16. The model computes ReLU and a row sum on a 1 × N FP32 input. The driver checks 17 values and the total, excluding startup and verification from the timer. Each row below shows median wall time in microseconds.

| Backend | N | Runner | PackedSession | Reference |
| --- | ---: | ---: | ---: | ---: |
| TensorFlow CPU | 256 | 159.445 | 159.736 | 824.271 |
| TensorFlow CPU | 65,536 | 241.364 | 219.167 | 373.014 |
| TensorFlow CPU | 1,000,000 | 2009.111 | 1440.218 | 686.987 |
| PyTorch CPU | 256 | 64.019 | 62.682 | 6.206 |
| PyTorch CPU | 65,536 | 150.617 | 129.920 | 16.590 |
| PyTorch CPU | 1,000,000 | 3100.520 | 2442.693 | 300.448 |
| PyTorch CUDA | 256 | 152.949 | 143.928 | 46.222 |
| PyTorch CUDA | 65,536 | 296.794 | 280.144 | 157.005 |
| PyTorch CUDA | 1,000,000 | 2418.460 | 2006.130 | 1315.591 |

The TensorFlow reference uses Polygraphy 0.53.6 `TfRunner` with a TensorFlow 2.22.1 compatibility session. For PyTorch 2.16.0, the CPU reference is direct eager execution because `PytRunner` requires CUDA. The CUDA reference uses the original `PytRunner`. Its kernel calls NumPy `astype` while its input validator expects Polygraphy dtypes. The driver requests NumPy dtypes, checks the feed separately before timing and calls `infer(check_inputs=False)` for that runner. The nested CUDA session timers differ in synchronization. Compare host-to-host wall times.

The separate worker adds communication and buffer costs, especially for small PyTorch models and large host tensors. The packed interface avoids conversion to comparison values. Linux uses a shared mapping for eligible frames. Run with `MTC_WORKER_SHM=0` to measure the socket fallback.

### TensorFlow conversion

With the [CPU framework environment](../docs/FRAMEWORKS.md#english) and a release build, run `taskset -c 6 python benchmarks/conversion.py --widths 16 262144 --trials 4 --opset 17`. Use a permitted core on your host. [Four trials](conversion.csv) alternate the first exporter and launch a new process for each file. Times include startup, framework imports, reading a frozen graph, both tf2onnx optimization steps, the ONNX checker and writing the result. Input generation and numerical checks are outside the timer. Both exports must match the NumPy ReLU and row sums exactly on ONNX Runtime.

| Bias elements | MoonTensorCheck median | Polygraphy median |
| ---: | ---: | ---: |
| 16 | 2,092.7 ms | 2,223.3 ms |
| 262,144 | 2,139.4 ms | 2,248.5 ms |

This run used TensorFlow CPU 2.22.1, tf2onnx 1.17.0 and Polygraphy 0.53.6 with one CPU thread on a shared host. The medians differed by 5–6% and the larger model had overlapping trial ranges. Both paths rely on the same converter. These timings describe one-off exports, including process startup.

### LPIPS image comparison

[Prepare the graph](../docs/PERCEPTUAL.md#english) and run `taskset -c 6 python benchmarks/perceptual.py target/perceptual/alex.onnx --trials 3 --repeats 31` on Linux. Each trial warms up five times and measures 31 full comparisons on one thread, with the inputs in memory and the models already open. The [raw trial medians](perceptual.csv) below use an Intel Core i7-13700H, ONNX Runtime 1.32.0, PyTorch 2.16.0+cpu and Polygraphy 0.53.6. CPU 6 was available on this machine. Choose a core available on yours.

| RGB size | MoonTensorCheck (ms) | Polygraphy (ms) | Speedup |
| --- | ---: | ---: | ---: |
| 64 × 64 | 1.774 | 3.864 | 2.18× |
| 224 × 224 | 25.737 | 31.134 | 1.21× |
| 512 × 512 | 143.318 | 170.394 | 1.19× |

The table reports the median of the three medians. The benchmark compares the native scorer and Polygraphy's `PerceptualMetricsCompareFunc` using the same AlexNet and LPIPS 0.1 weights. The test adapter repackages the verified legacy linear checkpoint to load on this PyTorch version. It supplies the initialized model to Polygraphy. Both sides include normalization, scoring and the final decision. The maximum observed absolute score difference was 5.97e-8. Other images, devices and thread counts may yield different results.

### ONNX graph edits

Use the [model environment](../docs/BACKENDS.md#english) and run `moon build --release` first. The [benchmark](graph.py) measures parsing an in-memory ONNX model, editing it and serializing the result. It excludes I/O, imports and fixture generation. Each run checks the edited graph with ONNX and compares every initializer value, the node types and input/output metadata with Polygraphy.

```sh
taskset -c 6 python benchmarks/graph.py --sizes 65536 1048576 --repeats 9
taskset -c 6 python benchmarks/graph.py --modes extract --sizes 8388608 --repeats 9
```

Median milliseconds after one warm-up on the same i7-13700H, ONNX 1.24.0 and Polygraphy 0.53.6. The fixture is a 256-row float32 matrix multiplication followed by Relu. Extraction keeps the matrix multiplication. Pruning selects two values per group of four on axis 0. The upstream Python pruner processes groups in a Python loop. These times apply to graph transformations and say nothing about GPU inference speed.

| Operation | Weight elements | MoonTensorCheck (ms) | Polygraphy (ms) |
| --- | ---: | ---: | ---: |
| Extract | 65,536 | 0.030 | 0.565 |
| Prune | 65,536 | 0.389 | 76.356 |
| Extract | 1,048,576 | 0.561 | 6.826 |
| Prune | 1,048,576 | 6.583 | 1,188.387 |
| Extract | 8,388,608 | 4.663 | 64.316 |

### Upper bounds on data-dependent shapes

After the release build, compile the initial implementation at `eaa2b1b` in a separate directory. Use the same MoonBit compiler and the ONNX environment above.

```sh
git worktree add --detach target/initial-bounds eaa2b1b
(cd target/initial-bounds && moon build -j 1 --release benchmarks)
taskset -c 6 python benchmarks/graph.py --modes bounds --controls 16 128 512 --repeats 11 --trials 6 --baseline target/initial-bounds/_build/native/release/build/benchmarks/benchmarks.exe
```

Each control feeds an independent Range. Each implementation adds one int64 Min per control with an upper bound of 64. The [paired trials](bounds.csv) alternate the order of the two native builds on one i7-13700H logical CPU. All three paths warm up once, then time 11 calls to parse, edit and serialize the same model. The table reports the median of six trial medians in milliseconds using ONNX 1.24.0 and Polygraphy 0.53.6.

| Controls | Original | Optimized | Polygraphy |
| ---: | ---: | ---: | ---: |
| 16 | 0.295 | 0.173 | 1.649 |
| 128 | 2.362 | 1.397 | 11.089 |
| 512 | 9.431 | 5.634 | 45.963 |

The optimized implementation emits each Min immediately after its producer using a single dependency order. At 512 controls this reduced median wall time by 40%. In [earlier unpaired runs](bounds-exploratory.csv) the Polygraphy median varied from 44 to 75 ms, so use the paired comparison for this host.

Outside timing, the benchmark checks ports, producer edges, bounds and both exported graphs. Polygraphy appends Min after consumers, so only its result is sorted before the ONNX checker runs. The [integration tests](../tests/backends/test_bounds.py) compare the actual ONNX Runtime outputs.

## 简体中文

在 Python 3.14 环境安装[测试依赖](../tests/requirements.txt)，从仓库根目录执行上面的两条命令，分别保存改动前后的数据。建议两次使用同一台机器、相同 CPU 亲和性、电源模式和工具链。加 `--sizes 4096 --repeats 2` 可快速验证，`--modes median quantile --skip-json` 只测中位数与分位数。

默认用 10 万、100 万对 float64 数值，预热 1 次、正式运行 7 次，取毫秒中位数。两边使用相同的二进制可精确表示的数据，并核对判定与两项误差或对应的指标分数。内存测试排除构造输入的时间。`strict` 使用零容差来覆盖大量超差的情况，其他模式两项容差均为 1e-5，分位点为 0.99。Polygraphy 0.53.6 在逐元素模式下也计算中位数等额外统计量，解读结果时需考虑两套 API 的工作量差异。

`json+elemwise` 从相同的缓存文件读取、解码并比较，Python 端用 `json.load` 与 NumPy 适配本项目格式。计时排除启动、导入依赖、生成数据和打印报告。Linux 上使用 GNU time 获取独立进程峰值 RSS，包含输入、运行时和库。表中的 `Poly/MTC` 是 Polygraphy 耗时除以 MoonTensorCheck 耗时。相对基线慢 20% 以上会提示复测，CI 仅检查数值一致性。

### 本机实测

[上表](#measurements)比较了优化前的 `923f533`、优化后的 `4b99c74` 和 Polygraphy 0.53.6。测试使用 i7-13700H 的同一个逻辑核心，预热一次后取 9 次运行的中位数。百万对数值的中位数和第 99 百分位数计算分别加速 10.09 倍和 20.09 倍。读取合计 35.05 MiB 的两份 JSON 并逐元素比较，加速 3.20 倍，进程峰值内存从 111.3 降至 82.2 MiB。

中位数和分位数现在按排名选值，最大误差复用诊断统计，均值直接用八个 float32 局部变量累加。输入顺序、文件格式、机器负载以及两个库额外执行的统计都会影响实际耗时。参见[全部测量数据](measurements.csv)和[解析及数值细节](../docs/PORTING.md#json-decoding)。

[四项指标](#scalar-metrics)使用相同机器和工具链，分别预热一次后取 13 次运行的中位数。对百万对输入，MoonTensorCheck 单次遍历同时累加各项乘积，不分配与输入等大的中间数组。实测仅代表这组数据及运行环境。

[Top-K](#top-k) 核对完整的前十名索引。对同一个百万元素向量，预热一次后取九次中位数，MoonTensorCheck 为 0.940 毫秒，Polygraphy 为 40.290 毫秒。前者只保留十个候选位置，后者的 NumPy 实现对整个向量做稳定排序。

[多轮比较](#multiple-iterations)复用两组百万元素输入，三轮的中间一轮完全相同，最终根据平均 L2 判定。九次运行的中位数分别为 1.693 和 165.481 毫秒，包含各自的多轮调度和诊断工作。若只关心 L2 计算，请看单向量指标表。

[NumPy 文件](#numpy-files)测试包含两份百万元素文件的读取、解码和逐元素比较。七次运行的中位数分别为 10.547 毫秒（NPY）、18.501 毫秒（未压缩 NPZ）和 112.455 毫秒（压缩 NPZ）。Python 端使用 NumPy 加载再交给 Polygraphy。压缩文件的耗时受数据分布和解压实现影响。

[Polygraphy 保存结果](#saved-polygraphy-results)使用同一份真实的 RunResults 文件，包含两个运行器各一组百万元素输出。读取和比较的中位耗时从 177.883 降至 27.465 毫秒，峰值内存从 128.0 降至 46.5 MiB。同轮 Polygraphy 为 124.788 毫秒和 90.6 MiB。

[按轮读取](#iteration-directories)测试让两个运行器每轮各输出 10 万个 float64 元素。每组轮换顺序启动 6 个独立进程，统计峰值内存和总耗时的中位数。64 轮单文件从 v0.26 的 234.9 MiB、236.721 ms 降到 v0.27 的 10.6 MiB、166.210 ms，Polygraphy 为 293.3 MiB、830.346 ms。分轮目录耗时接近，MoonTensorCheck 的内存增加了 1.3 MiB。三个工具的判定和平均 L2 一致，两个原生版本在两种布局下的完整报告也一致。实际内存仍取决于最大对齐批次、索引和保留的诊断结果。原始数据见 [16 轮](streaming-16.csv)和 [64 轮](streaming-64.csv)。

[输入列表](#input-lists)基准用 `--inputs` 查看每一轮的 10 万个 float64 数值，逐轮校验形状、类型、顺序、有限值数量、最小值、最大值和均值。在同一台机器上，64 轮单文件的峰值内存和时间中位数从 v0.28 的 330.7 MiB、692.140 ms 降至 v0.29 的 7.9 MiB、109.185 ms。用 Polygraphy 的 `StreamingDataLoader` 读取并用 NumPy 统计时为 163.3 MiB、312.433 ms。分轮目录下 v0.29 为 7.6 MiB、96.704 ms。每组启动 6 个独立进程，包含启动和导入时间，不涉及模型推理。详见 [16 轮](inputs-16.csv)和 [64 轮](inputs-64.csv)原始记录。

[输入生成](#synthetic-input-generation)用种子 1 生成 100 万个 float64 值。固定在 CPU 6，三种实现交替运行，每种取 4 组、每组 13 次。MoonTensorCheck 的中位耗时从 7.901 降至 5.667 毫秒，Polygraphy 为 6.504 毫秒。基准核对 17 个采样点，另用完整数组验证 12 种类型和多组种子。


### 多指标比较

[多指标基准](#multiple-criteria)用同一个文件计算 L2、余弦相似度、PSNR 和 SNR，逐项核对四次单指标命令的完整报告和 Polygraphy 的分数与判定。每轮每个运行器输出 10 万个 float64 数据。64 轮时，四次命令合计耗时中位数为 695.453 ms，单次多指标比较为 182.719 ms，Polygraphy 为 874.006 ms。峰值 RSS 中位数分别为 10.7、10.8 和 293.6 MiB。每组轮换执行 6 次，包含启动、导入、读文件、比较和输出 JSON 的时间。测量范围不含生成样本、验证报告和模型推理。详见 [16 轮](multiple-16.csv)和 [64 轮](multiple-64.csv)原始记录。

加上 `--split-runners` 并使用新的 CSV 文件名，可以测量[按轮对齐两个文件](#independent-runner-files)的开销。v0.32 用 `run --load-outputs` 读取基准和候选文件。Polygraphy 分别加载两个 `RunResults`，再用相同的四个指标比较。64 轮时，单次多指标比较的峰值 RSS 和耗时中位数分别为 10.2 MiB、177.305 ms，Polygraphy 为 214.8 MiB、847.050 ms。每增加一个来源，可能多保留一个批次。诊断信息也会随样本和指标数量增长。详见 [16 轮](columns-16.csv)和 [64 轮](columns-64.csv)原始记录。

### 联合校验与比较

[联合检查基准](#validation-with-four-criteria)从两个文件读取基准与候选结果，检查 NaN 和无穷值，并计算 L2、余弦相似度、PSNR 和 SNR。六轮测试轮换程序顺序，包含启动、读取和输出，未运行模型。每个运行器 64 轮、每轮 10 万个 float64 元素时，两次读取耗时中位数为 348.605 毫秒，一次联合检查为 183.945 毫秒，Polygraphy 为 1057.381 毫秒。对应的峰值 RSS 中位数分别为 10.4、10.3 和 214.7 MiB。小样本容易受到进程调度影响，详见[四轮原始数据](joint-4.csv)。

[单独测量校验循环](#finite-value-scan)时，各进程在计时前生成一个全为有限值的向量。100 万个 float64 元素的校验从 1.068 毫秒降至 0.719 毫秒，约降低 33%。Polygraphy 的默认校验还包含输出统计，耗时 27.479 毫秒。各程序提供的诊断内容不同，耗时只适用于这里的工作负载。[查看六轮原始测量](validation.csv)。

### 静态形状与样本形状

使用 [ONNX Runtime 环境](../docs/BACKENDS.md#简体中文)和发布模式构建的 CLI。[基准程序](shape_inference.py)在一串 Neg 算子后连接 NonZero。静态推断保留符号批量维度，非零元素个数仍是未知数。整图探测和切点探测共用一组有五个非零元素的样本。每次导出都必须通过 ONNX checker，并在 CPU 上返回正确的坐标矩阵。

```sh
python benchmarks/shape_inference.py --depths 4 64 --repeats 4
```

每个 CLI 先预热一次，再交替运行，报告耗时中位数，单位为毫秒。计时包括进程启动、必要的 Python 模块加载、推断和模型读写。校验单独执行。小模型的测试结果反映了包含启动开销的命令耗时。

### 分区常量折叠

按 [ONNX Runtime 说明](../docs/BACKENDS.md#简体中文)准备环境并构建原生 CLI。每张图中，独立的常量 Add 分别接入动态 Add。计时包括进程启动、模型加载、一轮折叠和写文件。预热后交替运行两个 CLI，报告中位数。每次导出后，在计时区间外运行 ONNX checker，并用 CPU 推理结果逐项对照 NumPy。

```sh
python benchmarks/fold_partitions.py --branches 2 8 --repeats 3
```

### Python 输出回调

```sh
python benchmarks/output_scripts.py --cycles 1 10 --repeats 4
python benchmarks/output_scripts.py --scores --cycles 1 10 --repeats 4
```

加上 `--scores` 后，回调保存 L2 测量值并按平均值判定。基准会检查每个阈值，并逐项核对两套 CLI 保存的置信度偏差。

每个周期用同一组 11 个 [A3 MNIST 样本](../examples/ascend/mnist-a3-9382.json)对比 CPU 结果。两个 CLI 读取同一份 Polygraphy JSON，执行相同的[两个 Python 回调](../examples/ascend/mnist_outputs.py)并保存报告。轮换执行顺序，每个 CLI 去掉首轮预热，输出耗时中位数，单位为毫秒。计时包括启动和文件读写，数据生成、结果核对和模型推理均不计入。每轮保存的数字和置信度检查都必须通过。

### 误差图开销

在 Linux 上完成 release 构建后执行 `python benchmarks/plots.py --sides 128 512 1024 --repeats 3`。交替启动关闭绘图和开启[两种 SVG 图](../docs/ERROR_PLOTS.md#简体中文)的独立进程。耗时包含读取两份 float64 NPY、比较、写图和捕获报告。第一轮只做预热。结果列出耗时中位数（毫秒）、子进程最大 RSS（KiB）和 SVG 总字节数。

最后一个元素的误差为 0.25，正好达到绝对容差边界。每次比较的报告必须相同，两张图都要保留该最大误差的位置。脚本还检查每个元素都已计入，且图的分块数受限。读取输入张量本身仍然需要与数据量成正比的内存。

### 输出布局与分位数内存开销

按[上面的命令](#output-layout-and-bounded-order-statistics)在同一逻辑核心上轮换三种实现的执行顺序。[六轮记录](comparison-trials.csv)每轮预热一次再比较 11 次。表内依次给出各轮中位耗时的中位数（毫秒）和进程峰值内存的中位数（MiB），后者包含输入和运行时。旧版先显式映射名称并转置，新版按参考顺序读取原张量，Polygraphy 关闭严格形状检查。三通道 512 × 512 的布局比较从 8.128 毫秒降至 4.112 毫秒。

大于 65,536 个元素时，中位数和分位数通过多次扫描限制候选缓冲区，结果仍为精确值。[419 万元素测试](comparison-scale.csv)中两项峰值均从约 131.5 MiB 降至 68.7 MiB，Polygraphy 约 261.8 MiB。耗时受数据分布和负载影响。[另一项 GPU 任务运行期间](comparison-busy.csv)，百万元素的第 99 百分位数从旧版 11.142 毫秒增至 13.332 毫秒。排名和感知评分仍可能分配转置副本。

### ONNX 测试目录转换

编译原生优化版 CLI，安装 [ONNX 测试依赖](../tests/backends/requirements.txt)和 GNU time。[测试脚本](onnx_cases.py)用同一个 MoonTensorCheck 可执行文件对两种 JSON 格式做往返转换，每组含一个 FP32 输入和一个等长的 FP32 参考输出。脚本不加载模型。每次导出都由 ONNX 重新读取两个 TensorProto 并和原件核对。计时排除准备、核验和清理阶段。

```sh
taskset -c 6 python benchmarks/onnx_cases.py --size 32768 --counts 4 64 --repeats 3
```

[实测结果](onnx-cases.csv)来自 Linux x86-64，Intel Core i7-13700H 的第 6 号逻辑 CPU。每条命令都启动新进程，预热一次，测三次。耗时取中位数，RSS 取峰值。用例从 4 组增到 64 组，原始数据从 1 MiB 增至 16 MiB。原生 JSON 导入和导出的最大峰值分别为 9,804 和 9,892 KiB，Polygraphy JSON 分别为 8,152 和 7,620 KiB。该结果只适用于本次固定的单张量大小。增大单个张量、加载模型做校验和保存更多用例的文件名都会增加内存需求。详见[数据交换说明](../docs/TENSORPROTO.md#导入模型测试目录)。

### ONNX Runtime 推理

按[运行库说明](../docs/BACKENDS.md#简体中文)准备环境，在 Linux 上执行 `taskset -c 6 python benchmarks/runner.py --repeats 101`。上表按 3 次独立进程的中位数记录微秒耗时。CPU 单线程执行 Relu、Add 和行求和，先预热 5 次。计入输入校验、运行和输出生成，排除加载模型和准备输入的时间。

普通接口每次在 Double 和 FP32 之间转换。PackedSession 接收已经准备好的原始字节，保留输出类型。100 万元素时两者分别为 1.48 和 0.64 毫秒，Polygraphy 为 0.61 毫秒。小模型更容易体现调用开销的差异。这组数据仅代表此模型和测试环境。

### TensorRT 直接推理

按[可选 SDK 模块说明](../docs/TENSORRT.md#简体中文)准备环境，运行 `python benchmarks/runner.py --backend trt --repeats 51`。同一个 FP32 引擎预热 5 次，每次测试检查 17 个采样值和行和。[实测记录](tensorrt.csv)使用 RTX 4060 笔记本 GPU、TensorRT 10.16.1.11、CUDA 13 和 Polygraphy 0.53.6。上表记录三组中位数，单位为微秒。计入输入校验、传输、同步和输出生成，排除构建、激活和生成样本。各后端的内部计时范围不同，跨工具对照以端到端时间为准。

100 万个元素时，普通接口从 4.955 毫秒降到 1.070 毫秒，原始字节接口为 0.984 毫秒，Polygraphy 为 1.271 毫秒。优化包括直接在锁页内存中转换 FP32，以及对至少 1 MiB 的设备缓冲区按 256 KiB 分块传输。另有[硬件测试](../tests/accelerators)逐个核对输出。用例主要体现调用、转换和传输成本，不能外推到其他模型或设备。

### 引擎加载

[实测数据](engine-io.csv)来自 Linux x86-64、RTX 4060 笔记本 GPU、TensorRT 10.16.1.11、CUDA 13 和 Polygraphy 0.53.6。每格依次列出耗时中位数（毫秒）和进程峰值常驻内存中位数（MiB）。每种权重规模构建一个 FP32 加法引擎，三种实现按六种顺序在独立进程中各读六次，核对输入输出名。计时从启动进程到退出，包含初始化、反序列化和元数据检查，排除生成模型和构建引擎。Polygraphy 包含 Python 解释器。

| 权重（MiB） | 旧版整文件读取 | 新版流式读取 | Polygraphy EngineFromPath |
| ---: | ---: | ---: | ---: |
| 1 | 197.8 / 512.8 | 202.3 / 511.6 | 277.4 / 496.8 |
| 16 | 296.8 / 528.5 | 284.3 / 529.4 | 397.4 / 514.2 |
| 32 | 298.4 / 529.4 | 252.3 / 520.6 | 353.0 / 504.8 |
| 64 | 384.4 / 551.8 | 364.5 / 529.6 | 444.0 / 540.6 |

64 MiB 权重时，新版峰值比旧版少 22.2 MiB。1 和 16 MiB 时差异小于 1.3 MiB，1 MiB 时新版稍慢。实测中 TensorRT 定位五次，权重通过两块 512 KiB 缓冲写入显存。`staging_bytes` 只统计这两块缓冲。CUDA、TensorRT 的其他分配和共享库的驻留页面都会影响整体峰值。各实现的计时区间有重叠。参见[复测命令](#engine-loading)，内存有限时可先指定 `--weight-mib 1`。

### TensorRT 上下文内存

按[显存示例](../docs/TRT_MEMORY.md#测试小型引擎)构建引擎，去掉 `--preview-features runtime_activation_resize_10_10` 再构建 `target/memory/fixed.engine`，按[上表的命令](#tensorrt-context-memory)分别运行。实测使用 RTX 4060 笔记本 GPU、TensorRT 10.16.1.11、50% 常驻权重预算，逐元素和逐批次字节数均与 Polygraphy 0.53.6 对照。[启用调整](trt-memory-resized.csv)后首批所需上下文显存比[默认设置](trt-memory-fixed.csv)少 19.6%。批次从 64 降回 1 时保留已有容量，整组峰值相同。

这组统计包含流式权重所需的临时显存，不计权重本身、输入输出和进程 RAM。小模型的常驻权重预算是 65,664 字节，临时显存为 131,584 字节。减小权重预算前需要同时核对这两项和主机内存余量。

### TensorRT 通道打包

在 CPU 上[复现实验](trt_layout.py)只需 C++17 编译器和[对照依赖](../tests/requirements.txt)，无需安装 GPU 或 TensorRT。请按实际机器调整 CPU 编号。

```sh
taskset --cpu-list 6 python benchmarks/trt_layout.py --trials 5 --repeats 51
```

[五轮原始数据](trt-layout.csv)采集于 i7-13700H 的逻辑 CPU 6，使用 GCC 15.2、`-O3`、Python 3.14.4、NumPy 2.5.5 和 Polygraphy 0.53.6。输入是形状为 `[2,C,89,113]` 的连续 FP16 数据。每轮预热一次，交替执行 51 次，下一轮倒转样例顺序。下表报告每轮耗时中位数的中位数。逐字节对照 Polygraphy 的打包结果及零填充，再核对解包后是否保留原始位模式。

| 通道数 | 向量宽度 | 原生打包（微秒） | 原生解包（微秒） | Polygraphy 打包（微秒） |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 2 | 39.35 | 42.38 | 167.86 |
| 3 | 16 | 29.19 | 42.05 | 168.29 |
| 16 | 16 | 67.67 | 132.44 | 106.83 |
| 33 | 16 | 209.25 | 283.20 | 439.49 |
| 32 | 32 | 131.14 | 263.20 | 165.70 |
| 35 | 32 | 223.88 | 312.88 | 1593.45 |

测试通过 ctypes 调用[生产代码](../backend/trt/native/layout.hpp)，复用预分配的目标缓冲，每次最多处理 256 KiB。为核对字节，测试保存完整的物理缓冲区。[实际推理](../docs/TRT_IO.md#执行通道布局转换)仅复用两块 256 KiB 中转内存。Polygraphy 的 `convert_linear_to_vectorized_format` 使用形状和向量描述，计时包含 NumPy 将转置视图写入连续缓冲区时的分配。结果仅代表主机端布局转换，不含 PCIe 传输、模型执行和格式选择。测试不同向量宽度用于验证排列计算，硬件支持的 FP16 组合取决于具体设备。

### TensorRT-RTX 推理

按照 [RTX 指南](../docs/RTX.md#简体中文)准备环境，设置 `POLYGRAPHY_USE_TENSORRT_RTX=1`，再执行 `taskset -c 6,8 python benchmarks/runner.py --backend rtx --repeats 71`。按本机情况选择 CPU 核心。每种规模共用一个 FP32 引擎，预热 5 次，核对 17 个采样值和行和。表中时间为[三组测量](rtx.csv)的中位数，单位为微秒，包含输入检查、进程通信、推理和生成独立输出，排除模型加载与激活。

测试使用 i7-13700H、RTX 4060 笔记本 GPU、TensorRT-RTX 1.8.2.18 和 Polygraphy 0.53.6。工作进程将符合条件的输出直接写入共享区，输入和输出各自最多向 CUDA 注册 4 MiB。256 个元素时有少量额外开销。100 万个元素时，原始字节接口从 2.089 毫秒降至 1.592 毫秒，仍比 Polygraphy 的 1.222 毫秒多约 30%。[硬件测试](../tests/rtx/check_shapes.py)在启用和关闭共享内存时都逐元素核对三个输出。

### CUDA 传输

[CUDA 原生包](../docs/CUDA.md#简体中文)的基准每次上传一份主机数据，再下载到新的主机张量。流式调用包含等待传输完成的时间。设备分配、框架导入、三次预热和逐字节验证在计时之外。各工具在独立进程中依次执行。[原始记录](cuda-copy.csv)保存每轮 51 次往返的中位数，下表为六轮的中位数，单位为微秒。每隔一轮反转顺序。

| 数据量 | 同步 | Polygraphy 同步 | 优化前使用流 | 优化后使用流 | Polygraphy 使用流 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 KiB | 6.34 | 48.26 | 629.83 | 6.01 | 48.48 |
| 128 KiB | 40.86 | 74.12 | 685.01 | 48.95 | 74.24 |
| 256 KiB | 80.97 | 103.73 | 746.28 | 84.05 | 105.11 |
| 512 KiB | 166.26 | 196.76 | 857.01 | 157.68 | 195.95 |
| 1 MiB | 325.41 | 353.22 | 1,052.83 | 327.58 | 356.01 |
| 4 MiB | 963.56 | 1,635.66 | 3,833.05 | 964.77 | 1,525.36 |

实测使用 i7-13700H、RTX 4060 笔记本 GPU、CUDA 运行库 13.3、驱动 API 13.5 和 Polygraphy 0.53.6。初版 `1adb59e` 在每次异步传输时重新申请和释放锁页内存。复用有上限的缓冲与完成事件后，1 KiB 往返从约 630 微秒降到 6 微秒。同步路径在上述规模的变化小于 2%。这些数字只衡量数据往返，未测模型推理或与其他 GPU 工作重叠的性能。

[第一组数据](cuda-first.csv)使用单方向 1 MiB 上限，1 MiB 往返中位数为 361.7 微秒，Polygraphy 为 353.9 微秒。[九种规模的对照](cuda-staging.csv)显示，1、16 和 512 KiB 使用锁页缓存更快。64、128、256 KiB 和 1 至 4 MiB 时，普通主机内存更快。默认上限取实测受益的最大尺寸 512 KiB，每条流最多缓存两个缓冲。并发流较多时可以设置 `pinned_limit=0`。参见[复测命令](#cuda-copies)。

### TensorRT Python 插件

按照[插件指南](../docs/PYTHON_PLUGINS.md#简体中文)编译可选扩展，确认示例代码可信，再按[英文部分](#tensorrt-python-plugins)的命令运行三轮。使用 i7-13700H、RTX 4060 笔记本 GPU、TensorRT 10.16.1.11 和 Polygraphy 0.53.6。每次测试共用一个带设备复制节点的 FP32 引擎，预热 5 次后计时 51 次。三个接口的 17 个采样值和行和一致。[原始记录](trt-python.csv)包含进程通信和生成独立输出的耗时，不计构建和激活时间。

百万元素的整次调用中位耗时由 2.697 毫秒降到 1.996 毫秒，原始字节接口由 2.391 毫秒降到 1.835 毫秒，后者仍比同期 Polygraphy 的 1.297 毫秒多用约 42%。两个较小规模都快于 Polygraphy，其中 65,536 个元素时原始字节接口比优化前多用约 7%。新路径在传输达到 256 KiB 时复用现有缓冲区，每个方向最多注册 4 MiB。[GPU 测试](../tests/accelerators/test_python_plugins.py)逐元素核对跨越阈值的输出和空输出。

### 插件参考计算

在[后端测试环境](../tests/backends/requirements.txt)中运行 `taskset -c 6 python benchmarks/runner.py --backend pluginref --repeats 51`。输入为 `[1, 1, N]` 的 FP32 张量，依次做实例归一化与均值方差归一化。双方各预热 5 次，每组计时 51 次。校验采样点和均值的时间另计。[集成测试](../tests/backends/test_pluginref.py)另外逐元素验证不同轴与非整块尾部。

在同一 i7-13700H 的逻辑 CPU 6 上，取[五组结果](pluginref.csv)的中位数。256 个元素时两边耗时分别为 3.103 和 87.839 微秒，65,536 个元素为 178.155 和 248.309 微秒，100 万个元素为 3.139 和 2.923 毫秒。原生 FP32 路径对规则布局启用向量化，其他布局及平台保留 MoonBit 实现。大张量的双精度内部存储仍有读写开销。

### 框架运行器

按[框架说明](../docs/FRAMEWORKS.md#简体中文)准备环境，执行 `taskset -c 6 python benchmarks/frameworks.py --backend tf --repeats 51`，再换为 `pyt` 和 CUDA 环境的 `pyt-cuda`。[表格](#framework-runners)和[原始记录](frameworks.csv)使用 i7-13700H、单线程、RTX 4060 笔记本 GPU，预热 5 次，取 3 组中位数。每次输入 1 × N 的 FP32 张量，做 ReLU 和行求和。以完整调用的微秒数比较，启动和验证时间另计。

TensorFlow 2.22.1 用兼容会话接入 Polygraphy 0.53.6。PyTorch 2.16.0 的 CPU 对照直接运行模型，CUDA 对照调用原版 `PytRunner`。后者的计算路径使用 NumPy 类型，校验器要求 Polygraphy 类型，因此在计时前验证输入并关闭其重复校验。CUDA 内部计时的同步范围不同。独立进程仍有通信和缓冲区开销，原始字节接口省去转换。设置 `MTC_WORKER_SHM=0` 可单独测量套接字路径。

### TensorFlow 转换

配置好 [CPU 框架环境](../docs/FRAMEWORKS.md#简体中文)和发布版后，执行 `taskset -c 6 python benchmarks/conversion.py --widths 16 262144 --trials 4 --opset 17`，按机器情况选择可用的 CPU 核心。[四轮原始记录](conversion.csv)交替指定先运行的工具。每次都启动新进程，计入框架导入、读取冻结图、两阶段优化、ONNX 检查和写盘。输入生成与数值验证在计时以外进行。两个模型都要在 ONNX Runtime 上逐元素匹配 NumPy 计算的 ReLU 和逐行求和。

测试使用 TensorFlow CPU 2.22.1、tf2onnx 1.17.0 和 Polygraphy 0.53.6，在共享主机上绑定一个 CPU 核心。偏置长度为 16 时，MoonTensorCheck 与 Polygraphy 耗时中位数分别为 2,092.7 和 2,223.3 毫秒。长度为 262,144 时分别为 2,139.4 和 2,248.5 毫秒。两组中位数相差约 5% 到 6%，较大模型的耗时区间有重叠。两端都使用 tf2onnx，数据反映包含启动时间的单次导出开销。

### LPIPS 图像比较

按[教程](../docs/PERCEPTUAL.md#简体中文)准备模型，再运行 `taskset -c 6 python benchmarks/perceptual.py target/perceptual/alex.onnx --trials 3 --repeats 31`。请按本机可用核心调整 CPU 编号。每次预热 5 轮，在单线程和内存输入下统计 31 轮的中位数，再取三次试验的中位数。计时包含归一化、模型计算和判定，排除文件读取和模型初始化。

在 i7-13700H 上，64、224、512 像素边长的 RGB 图像分别耗时 1.774、25.737、143.318 毫秒。Polygraphy 0.53.6 分别为 3.864、31.134、170.394 毫秒。双方使用相同的 AlexNet 和 LPIPS 0.1 权重。测试将校验过的旧版线性层权重重新封装后交给 PyTorch 加载，再由 Polygraphy 直接计算分数。最大绝对分差为 5.97e-8。[原始数据](perceptual.csv)仅反映本机和这组输入。

### ONNX 计算图编辑

准备[模型依赖](../docs/BACKENDS.md#简体中文)，运行 `moon build --release` 后执行[上方命令](#onnx-graph-edits)。测试在同一个逻辑核心上预热一次，计时九次取中位数。计入内存解析、编辑和序列化，排除读写文件、导入依赖和生成输入。每组都用 ONNX 检查模型并核对所有权重、节点类型和输入输出元数据。

示例图由矩阵乘法和 Relu 组成。含 1,048,576 个 FP32 权重时，提取子图耗时 0.561 毫秒，Polygraphy 为 6.826 毫秒。沿第零轴剪枝耗时 6.583 毫秒，Polygraphy 的 Python 逐组实现为 1,188.387 毫秒。数据仅描述该模型的编辑耗时，不能据此推断 GPU 推理性能。

### 数据依赖形状的上限

按[英文部分](#upper-bounds-on-data-dependent-shapes)的命令编译初版和优化版。每个控制张量对应一个 Range，三种实现都为每处插入一个上限为 64 的 int64 Min。在同一个 i7-13700H 逻辑核上交替运行两个原生版本，使用 ONNX 1.24.0 和 Polygraphy 0.53.6。每轮预热一次，随后测量 11 次内存解析、改图和序列化，取[六轮中位时间](bounds.csv)的中位数。

优化版只计算一次依赖顺序，在生成张量的节点之后直接插入 Min。512 个控制张量时，中位耗时由 9.43 毫秒降至 5.63 毫秒，减少约 40%，Polygraphy 为 45.96 毫秒。[先前分开测量](bounds-exploratory.csv)时，Polygraphy 的中位耗时在 44 至 75 毫秒之间波动，因此采用交替测量的数据。

计时结束后检查各端口、每个上限和对应的连接。Polygraphy 将 Min 追加到使用方之后，因此仅对上游结果排序，再运行 ONNX 检查器。MoonTensorCheck 已按依赖顺序生成模型。[集成测试](../tests/backends/test_bounds.py)还会用 ONNX Runtime 对照实际输出。

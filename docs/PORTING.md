# Polygraphy porting guide

MoonTensorCheck compares saved outputs and in-memory tensors. Its numerical reference is [NVIDIA Polygraphy 0.53.6][version] from TensorRT commit [`98adec8234`][revision]. The [test dependencies](../tests/requirements.txt) pin the same release. The port covers floating-point elementwise comparison and single-set validation. Model execution, GPU backends, calibration, postprocessing and the other Polygraphy metrics are outside v0.1.

## Package boundaries

```text
cmd/moontensorcheck  →  root library (lib.mbt)  →  comparator
                                 │                    ↑
                                 └──────→ json ───────┘
```

- The [root package](../lib.mbt) exposes `parse`, `from_tensors`, `compare`, `compare_named`, `validate` and the report types through one import. It keeps the original `@mtc.InvalidInput` constructor available to callers.
- The [JSON reader](../json/serde.mbt) decodes documents and special float strings. Both the reader and in-memory callers use [the same validator](../comparator/tensor.mbt) to build an ordered set of tensors.
- The [comparator](../comparator) operates on immutable shapes and samples. It has no dependency on the JSON reader, filesystem or CLI. The report types derive `ToJson` for consumers.
- The [native CLI](../cmd/moontensorcheck) handles arguments, file access, output formatting and exit codes. A future input adapter can call `from_tensors` without changing the numerical code.

## Source map

The links in the first column point to the pinned revision. A matching responsibility in the table does not imply identical APIs or file formats.

| Polygraphy | MoonTensorCheck | Scope |
| --- | --- | --- |
| [`comparator/struct.py`][struct] | [`tensor.mbt`](../comparator/tensor.mbt), [`struct.mbt`](../comparator/struct.mbt) | One named set per side. The report records status, metadata, statistics and samples. |
| [`Comparator.compare_accuracy`][orchestrator] and [`run_comparison`][run] | [`comparator.mbt`](../comparator/comparator.mbt) | Match names, check dimensions, dispatch comparisons and preserve reference order. |
| [`SimpleCompareFunc`][criterion] and its [elementwise mask][mask] | [`compare.mbt`](../comparator/compare.mbt) | Absolute and relative errors, zero denominators, signed infinities and inclusive tolerances. |
| [`comparator/util.py`][stats] | [`stats.mbt`](../comparator/stats.mbt) | One pass computes counts and maxima. Store the first ten failures with zero-based coordinates. |
| [`value_or_from_dict`][bounds] | [`compare_named`](../comparator/comparator.mbt) | Separate absolute and relative maps use exact reference names. Global arguments correspond to the upstream empty-string fallback. Unknown names are rejected to surface typos. |
| [`Comparator.validate`][validation] | [`validate.mbt`](../comparator/validate.mbt) | One materialized set, all outputs in input order. No streaming or early termination. Counts and bounded samples extend the upstream boolean verdict. |
| [`json/serde.py`][serde] | [`json/serde.mbt`](../json/serde.mbt) | MoonTensorCheck uses its own [document format](../README.md#input-format). Polygraphy run files require conversion. |

## Compatibility and deliberate differences

| Topic | Behavior |
| --- | --- |
| Operand order | MoonTensorCheck accepts reference first. Polygraphy divides by its second operand, so the test calls it with actual first. |
| Precision | JSON records the source dtype. Export values after rounding in the producer. Both sides of the differential test use float64. |
| Names and shapes | Upstream can [fall back to substrings or positions][names]. Here names are exact and case-sensitive. An extra or missing name fails. Equal element counts alone cannot make two shapes match. |
| Floating-point values | Either tolerance may pass, including equality. Only a zero denominator is replaced by 2⁻⁵². NaN fails. Matching infinities require explicit opt-in. |
| Single-set validation | NaN checking defaults on. Infinity checking defaults off. The latter uses a finiteness test in 0.53.6, so it rejects NaN even with the dedicated NaN check off. Each invalid element counts once. |
| Empty tensors | Equal empty shapes pass. Polygraphy 0.53.6 returns zero maxima. MoonTensorCheck returns a zero mismatch ratio and omits extrema and coordinates. |
| Diagnostics | Maxima ignore NaN differences. A tensor with no usable differences has no maximum. The first occurrence wins ties. Counts include all pairs even after the sample limit. |

## Single-set validation matrix

Polygraphy 0.53.6 implements `check_inf` with `isfinite`. The table shows the verdict for a tensor containing only the indicated value. Finite values always pass.

| `check_nan` | `check_inf` | NaN | +Inf or −Inf |
| --- | --- | --- | --- |
| false | false | Pass | Pass |
| true (default) | false (default) | Fail | Pass |
| false | true | Fail | Fail |
| true | true | Fail | Fail |

The [MoonBit regression test](../ecosystem_test.mbt) isolates a single NaN so that an infinity cannot mask the verdict. The [Polygraphy tests](../tests/test_polygraphy.py) compare all four flag combinations with real `RunResults` for NaN, infinity and mixed outputs.

## How to verify a change

1. Add a small hand-computed case to [the comparator tests](../comparator/compare_test.mbt). Use exactly representable values for threshold boundaries.
2. Run [the CLI tests](../tests/test_cli.py) for file, name, schema and exit-code behavior. These tests only use the Python standard library.
3. Run [the differential tests](../tests/test_polygraphy.py) for shape and numerical behavior. They check whole tensors, then request individual Polygraphy verdicts to derive mismatch counts and sample indices. Maxima are checked where the upstream metric is defined.
4. When updating Polygraphy, review its comparison and name-matching code, refresh the version and links here, and explain any changed expectations. Keep the [Apache-2.0 license](../LICENSE), upstream attribution and modification notices with adapted code.

See [CONTRIBUTING.md](../CONTRIBUTING.md) for the commands.

[revision]: https://github.com/NVIDIA/TensorRT/commit/98adec82349b3ae22aa3f753d733b9a1a84d497d
[version]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/__init__.py
[struct]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/struct.py
[orchestrator]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/comparator.py#L555
[run]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L580
[criterion]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L965-L990
[mask]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/compare.py#L1022-L1027
[stats]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/util.py
[serde]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/json/serde.py
[names]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/util/util.py#L55-L77
[bounds]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/util/util.py#L147
[validation]: https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/comparator/comparator.py#L834

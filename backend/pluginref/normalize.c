// SPDX-License-Identifier: Apache-2.0
//
// Contiguous FP32 normalization over borrowed MoonBit tensors. Use four
// independent accumulators for the reduction, then write the output once.
#include <math.h>
#include <moonbit.h>
#include <stdint.h>

// Preserve FP32 rounding at each operation while allowing vectorized loops.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__) && !defined(__TINYC__)
#pragma GCC optimize("O3", "fp-contract=off")
#if defined(__x86_64__) && defined(__GLIBC__) && __GNUC__ >= 9
// Keep the baseline build usable on older CPUs. The dynamic loader selects
// the wider loops only on systems that can execute them.
__attribute__((target_clones("avx", "default")))
#endif
#endif

MOONBIT_FFI_EXPORT double *
mtc_pluginref_normalize_f32(const double *data, const double *scale,
                            const double *bias, int32_t groups, int32_t span,
                            double epsilon) {
  const int64_t length = Moonbit_array_length(data);
  const int64_t channels = Moonbit_array_length(scale);
  const int64_t stride = (int64_t)groups * span;
  if (groups <= 0 || span <= 0 || stride > length || length % stride != 0 ||
      channels != Moonbit_array_length(bias) ||
      (channels && (stride != length || groups % channels != 0))) {
    return moonbit_make_double_array_raw(0);
  }
  const int64_t width = length / groups;
  double *output = moonbit_make_double_array_raw((int32_t)length);
  for (int64_t group = 0; group < groups; ++group) {
    const int64_t first = group * span;
    double sums[4] = {0};
    double squares[4] = {0};
    for (int64_t start = first; start < length; start += stride) {
      int64_t i = start;
      const int64_t end = start + span;
      for (; i + 4 <= end; i += 4) {
        for (int lane = 0; lane < 4; lane++) {
          const float value = (float)data[i + lane];
          sums[lane] += value;
          if (!channels)
            squares[lane] += value * value;
        }
      }
      for (; i < end; i++) {
        const float value = (float)data[i];
        sums[0] += value;
        if (!channels)
          squares[0] += value * value;
      }
    }
    const float mean =
        (float)(((sums[0] + sums[1]) + (sums[2] + sums[3])) / width);
    if (channels) {
      int64_t i = first;
      const int64_t end = first + span;
      for (; i + 4 <= end; i += 4) {
        for (int lane = 0; lane < 4; lane++) {
          const float value = (float)data[i + lane] - mean;
          squares[lane] += value * value;
        }
      }
      for (; i < end; i++) {
        const float value = (float)data[i] - mean;
        squares[0] += value * value;
      }
    }
    const float second =
        (float)(((squares[0] + squares[1]) + (squares[2] + squares[3])) /
                width);
    if (channels) {
      const float denom = sqrtf(second + (float)epsilon);
      const float weight = (float)scale[group % channels];
      const float offset = (float)bias[group % channels];
      for (int64_t i = first; i < first + span; i++)
        output[i] = weight * ((float)data[i] - mean) / denom + offset;
    } else {
      const float denom = sqrtf(second - mean * mean) + (float)epsilon;
      for (int64_t start = first; start < length; start += stride) {
        for (int64_t i = start; i < start + span; i++)
          output[i] = ((float)data[i] - mean) / denom;
      }
    }
  }
  return output;
}

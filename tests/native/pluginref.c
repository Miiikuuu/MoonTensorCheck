// SPDX-License-Identifier: Apache-2.0
// Build against the same MoonBit allocator and header as the CLI.
#include <assert.h>
#include <math.h>
#include <moonbit.h>
#include <stdio.h>
#include <stdlib.h>
extern double *mtc_pluginref_normalize_f32(const double *, const double *,
                                           const double *, int32_t, int32_t,
                                           double);
int main(void) {
  double *none = moonbit_make_double_array_raw(0);
  int cases = 0;
  for (int batch = 1; batch <= 5; batch++)
    for (int channels = 1; channels <= 7; channels++)
      for (int width = 1; width < 309; width += 3) {
        int n = batch * channels * width;
        double *x = moonbit_make_double_array_raw(n);
        double *s = moonbit_make_double_array(channels, 0.75);
        double *b = moonbit_make_double_array(channels, -0.25);
        for (int j = 0; j < n; j++)
          x[j] = (j % 16 - 8) / 16.0;
        double *a =
            mtc_pluginref_normalize_f32(x, s, b, channels * batch, width, 1e-5);
        double *m =
            mtc_pluginref_normalize_f32(x, none, none, channels, width, 1e-9);
        assert(Moonbit_array_length(a) == n && Moonbit_array_length(m) == n);
        for (int i = 0; i < n; i++)
          assert(isfinite(a[i]) && isfinite(m[i]));
        double *bad =
            mtc_pluginref_normalize_f32(x, s, none, channels, width, 0);
        assert(Moonbit_array_length(bad) == 0);
        double *mismatch =
            mtc_pluginref_normalize_f32(x, none, none, 0, width, 0);
        assert(Moonbit_array_length(mismatch) == 0);
        moonbit_decref(mismatch);
        double *oversize =
            mtc_pluginref_normalize_f32(x, none, none, INT32_MAX, INT32_MAX, 0);
        assert(Moonbit_array_length(oversize) == 0);
        moonbit_decref(oversize);
        moonbit_decref(bad);
        moonbit_decref(a);
        moonbit_decref(m);
        moonbit_decref(x);
        moonbit_decref(s);
        moonbit_decref(b);
        ++cases;
      }
  moonbit_decref(none);
  printf("%d shape combinations passed\n", cases);
}

_Noreturn void moonbit_panic(void) { abort(); }

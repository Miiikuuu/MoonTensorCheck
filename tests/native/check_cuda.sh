#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Test the dynamic loader and ownership rules with delayed copies on CPU.
set -euo pipefail
moon_home=$(cd "$(dirname "$(command -v moon)")/.." && pwd)
work=$(mktemp -d)
trap 'rm -f "$work/check" "$work/libfake_cuda.so" "$work/libtest.so" && rmdir "$work"' EXIT
flags=(-std=c11 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -ffunction-sections)
cc "${flags[@]}" -Wall -Wextra -Werror -shared -fPIC tests/native/fake_cuda.c \
    -o "$work/libfake_cuda.so"
cc "${flags[@]}" -Wl,--gc-sections -I"$moon_home/include" \
    tests/native/cuda.c "$moon_home/lib/runtime/runtime.c" \
    -L"$work" -Wl,-rpath,"$work" -lfake_cuda -ldl -lm -o "$work/check"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
    "$work/check" "$work/libfake_cuda.so"

# The MoonBit executable uses the same double without the ASan runtime.
cc -std=c11 -O1 -shared -fPIC tests/native/fake_cuda.c -o "$work/libtest.so"
MTC_CUDA_TEST_RUNTIME="$work/libtest.so" moon test -j 1 cuda --deny-warn

#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Exercise the native normalization loops and worker transport so
# AddressSanitizer can see the lifetime and extent of each array.
set -euo pipefail
moon_home=$(cd "$(dirname "$(command -v moon)")/.." && pwd)
work=$(mktemp -d)
trap 'rm -f "$work/check" "$work/worker" && rmdir "$work"' EXIT
cc -std=c11 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer \
    -ffunction-sections -Wl,--gc-sections -I"$moon_home/include" \
    tests/native/pluginref.c backend/pluginref/normalize.c \
    "$moon_home/lib/runtime/runtime.c" -lm -o "$work/check"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 "$work/check"
cc -std=c11 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer \
    -ffunction-sections -Wl,--gc-sections -I"$moon_home/include" \
    tests/native/worker.c internal/worker/transport.c internal/worker/tensors.c \
    "$moon_home/lib/runtime/runtime.c" -lm -o "$work/worker"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 "$work/worker"

bash tests/native/check_cuda.sh

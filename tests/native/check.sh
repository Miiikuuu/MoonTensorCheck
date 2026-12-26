#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Exercise the native normalization loops and worker transport so
# AddressSanitizer can see the lifetime and extent of each array.
set -euo pipefail
moon_home=$(cd "$(dirname "$(command -v moon)")/.." && pwd)
work=$(mktemp -d)
trap 'rm -f "$work/check" "$work/worker" "$work/ort_providers" "$work/plan_file" "$work/trt_outputs" "$work/trt_layout" "$work/trt_debug" "$work/stream.plan" && rmdir "$work"' EXIT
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
cc -std=c11 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer \
    -ffunction-sections -Wl,--gc-sections -I"$moon_home/include" \
    tests/native/ort_providers.c "$moon_home/lib/runtime/runtime.c" -ldl -lm -o "$work/ort_providers"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 "$work/ort_providers"

c++ -std=c++17 -Wall -Wextra -Werror -g -O1 -fsanitize=address,undefined \
    -fno-omit-frame-pointer tests/native/plan_file.cpp -o "$work/plan_file"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 "$work/plan_file" "$work"

c++ -std=c++17 -Wall -Wextra -Werror -g -O1 -fsanitize=address,undefined \
    -fno-omit-frame-pointer tests/native/trt_outputs.cpp -o "$work/trt_outputs"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 "$work/trt_outputs"

c++ -std=c++17 -Wall -Wextra -Werror -g -O1 -fsanitize=address,undefined \
    -fno-omit-frame-pointer tests/native/trt_layout.cpp -o "$work/trt_layout"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 "$work/trt_layout"

c++ -std=c++17 -Wall -Wextra -Werror -g -O1 -fsanitize=address,undefined \
    -fno-omit-frame-pointer tests/native/trt_debug.cpp -o "$work/trt_debug"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 "$work/trt_debug"

bash tests/native/check_cuda.sh
bash tests/native/check_ascend.sh

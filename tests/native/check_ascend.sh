#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CPU coverage for the optional Linux loader plus an opt-in SDK ABI check.
set -euo pipefail
moon_home=$(cd "$(dirname "$(command -v moon)")/.." && pwd)
work=$(mktemp -d)
trap 'rm -f "$work/check" "$work/libfake_ascend.so" "$work/libtest.so" && rmdir "$work"' EXIT
flags=(-std=c11 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -ffunction-sections)
cc "${flags[@]}" -Wall -Wextra -Werror -shared -fPIC tests/native/fake_ascend.c \
    -o "$work/libfake_ascend.so"
cc "${flags[@]}" -Wl,--gc-sections -I"$moon_home/include" \
    tests/native/ascend.c "$moon_home/lib/runtime/runtime.c" \
    -L"$work" -Wl,-rpath,"$work" -lfake_ascend -ldl -lm -pthread -o "$work/check"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
    "$work/check" "$work/libfake_ascend.so"
cc -std=c11 -O1 -shared -fPIC tests/native/fake_ascend.c -o "$work/libtest.so"
MTC_ASCEND_TEST_RUNTIME="$work/libtest.so" moon test -j 1 backend/ascend --deny-warn
MTC_ASCENDCL_LIBRARY="$work/libtest.so" MTC_FAKE_ACL_CASE=batch \
    moon run -j 1 examples/ascend -- demo.om >/dev/null
if [[ -n "${ASCEND_HOME_PATH:-}" && -f "$ASCEND_HOME_PATH/include/acl/acl.h" ]]; then
    cc -std=c11 -Wall -Wextra -Werror -DMTC_ASCEND_CHECK_SDK \
        -isystem "$ASCEND_HOME_PATH/include" -I"$moon_home/include" \
        -fsyntax-only backend/ascend/acl.c
fi

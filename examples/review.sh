#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Exercise the public CLI with the three sets of checked-in review inputs.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# == 0 ]]; then
    moon build -j 1 cmd/moontensorcheck
    cli=_build/native/debug/build/cmd/moontensorcheck/moontensorcheck.exe
elif [[ $# == 1 && $1 == --built-release ]]; then
    # CI has just built the full project. Reuse that exact executable.
    cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
elif [[ $# == 2 && $1 == --cli ]]; then
    cli=$2
else
    printf '%s\n' 'Usage: bash examples/review.sh [--built-release | --cli PATH]' >&2
    exit 2
fi

if [[ ! -x "$cli" ]]; then
    printf 'Missing CLI %s. Run without arguments to build it.\n' "$cli" >&2
    exit 2
fi

function check_comparison {
    local expected=$1 status=0 report
    shift
    printf '\n$ moontensorcheck'
    printf ' %q' "$@"
    printf '\n'
    report=$("$cli" "$@") || status=$?
    printf '%s\n' "$report"
    if [[ $status != "$expected" ]]; then
        printf 'Expected exit code %s, received %s\n' "$expected" "$status" >&2
        exit 1
    fi
    last_report=$report
}

function expect_line_fragment {
    if [[ $last_report != *"$1"* ]]; then
        printf 'Missing result: %s\n' "$1" >&2
        exit 1
    fi
}

printf '\n1. Matrix product / 矩阵乘法\n'
check_comparison 1 examples/matmul/reference.json examples/matmul/actual.json --atol 0.001 --rtol 0
expect_line_fragment 'mismatches=1/6'
expect_line_fragment '[1,2] reference=1 actual=1.004'

printf '\n2. FP32 and FP16 / 分层精度\n'
check_comparison 1 examples/layers/fp32.json examples/layers/fp16.json --atol 0.001 --rtol 0
expect_line_fragment 'pass "normalize"'
expect_line_fragment 'mismatches=1/4 ratio=0.25'
expect_line_fragment 'FAIL first_failure="conv"'

printf '\n3. Regression / 回归检查\n'
check_comparison 0 examples/regression/reference.json examples/regression/pass.json
expect_line_fragment 'PASS'
check_comparison 1 examples/regression/reference.json examples/regression/fail.json
expect_line_fragment 'shape_mismatch "features"'
expect_line_fragment 'mismatch "scores"'
expect_line_fragment 'missing "label"'
expect_line_fragment 'unexpected "debug"'
expect_line_fragment 'FAIL first_failure="features"'

printf '\nAll 4 results matched expectations. / 4 次比较结果均符合预期。\n'

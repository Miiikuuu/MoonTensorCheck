#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# A small ONNX model with exact binary fractions. Requires CANN and ATC.
set -euo pipefail
usage() {
    echo "Usage: bash smoke.sh CLI (SOC | --npu-id N [--chip-id N]) NEW_DIRECTORY [LOGICAL_DEVICE]" >&2
    exit 2
}
[[ $# -ge 3 ]] || usage
here=$(cd "$(dirname "$0")" && pwd)
cli=$1
shift
if [[ $1 == --npu-id ]]; then
    target=(--npu-id "$2")
    shift 2
    if [[ ${1:-} == --chip-id ]]; then
        [[ $# -ge 3 ]] || usage
        target+=(--chip-id "$2")
        shift 2
    fi
else
    [[ $1 != -* ]] || usage
    target=(--soc-version "$1")
    shift
fi
[[ $# -ge 1 && $# -le 2 && $1 != -* ]] || usage
out=$1
device=${2:-0}
[[ $device =~ ^[0-9]+$ ]] || usage
mkdir -- "$out"
check_board() {
    if [[ ${target[0]} == --npu-id ]]; then
        "$cli" inspect board --ascend "${target[@]}" --require-healthy --json >"$out/board.json"
    fi
}
check_board
"$cli" inspect runtime --ascend --json >"$out/runtime.json"
"$cli" convert "$here/changed.onnx" -o "$out/demo.om" \
    "${target[@]}" --input-format ND --precision-mode-v2 origin \
    --input-shapes 'x:[-1,2]' --dynamic-batch-size 1,2,4
"$cli" inspect model "$out/demo.om" --atc "${target[@]}" --json >"$out/compilation.json"
check_board
"$cli" inspect model "$out/demo.om" --device "$device" --json \
    --save-input-metadata "$out/inputs-metadata.json" >"$out/model.json"
"$cli" run "$out/demo.om" --name npu --device "$device" --stream \
    --load-inputs "$here/inputs.json" --load-outputs "$here/expected.json" \
    --pair 1 0 --atol 0 --rtol 0 --save-outputs "$out/outputs" --json \
    >"$out/report.json"
echo "All five iterations matched. See $out/report.json."

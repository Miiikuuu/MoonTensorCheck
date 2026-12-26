#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# A small ONNX model with exact binary fractions. Requires CANN and ATC.
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: bash smoke.sh CLI SOC NEW_DIRECTORY [LOGICAL_DEVICE]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
cli=$1
soc=$2
out=$3
device=${4:-0}
mkdir -- "$out"
"$cli" inspect runtime --ascend --json >"$out/runtime.json"
"$cli" convert "$here/changed.onnx" -o "$out/demo.om" \
    --soc-version "$soc" --input-format ND --precision-mode-v2 origin \
    --input-shapes 'x:[-1,2]' --dynamic-batch-size 1,2,4
"$cli" inspect model "$out/demo.om" --device "$device" --json \
    --save-input-metadata "$out/inputs-metadata.json" >"$out/model.json"
"$cli" run "$out/demo.om" --name npu --device "$device" --stream \
    --load-inputs "$here/inputs.json" --load-outputs "$here/expected.json" \
    --pair 1 0 --atol 0 --rtol 0 --save-outputs "$out/outputs" --json \
    >"$out/report.json"
echo "All five iterations matched. See $out/report.json."

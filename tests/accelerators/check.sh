#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Separate processes release imported SDKs and their caches between suites.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="tests:tests/backends:tests/accelerators${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if (( $# == 0 )); then
    set -- tests/accelerators/test_*.py
fi
for file in "$@"; do
    module=${file##*/}
    module=${module%.py}
    if [[ ! $module =~ ^test_[a-zA-Z0-9_]+$ || ! -f tests/accelerators/$module.py ]]; then
        printf 'Unknown accelerator suite: %s\n' "$file" >&2
        exit 2
    fi
    python -m unittest -v "$module"
done

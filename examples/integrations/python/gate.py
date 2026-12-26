# SPDX-License-Identifier: Apache-2.0
"""Call the native comparison CLI from a Python project."""

import json
import subprocess
from pathlib import Path


def compare(mtc, folder, reference, actual, *, atol, exact=()):
    """Write replayable inputs and return the CLI report, including numerical failures."""
    import numpy as np

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    np.savez(folder / "reference.npz", allow_pickle=False, **reference)
    np.savez(folder / "actual.npz", allow_pickle=False, **actual)
    report = compare_saved(mtc, folder, atol=atol, exact=exact)
    (folder / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return report


def compare_saved(mtc, folder, *, atol, exact=()):
    """Recheck two NPZ files without importing NumPy or overwriting the saved report."""
    folder = Path(folder)
    args = [
        mtc,
        folder / "reference.npz",
        folder / "actual.npz",
        "--json",
        "--atol",
        str(atol),
        "--rtol",
        "0",
    ]
    for name in exact:
        args.extend(["--atol-for", name, "0"])
    result = subprocess.run(args, capture_output=True, check=False, timeout=30)
    if result.returncode not in (0, 1):
        result.check_returncode()
    report = json.loads(result.stdout)
    if report["passed"] is not (result.returncode == 0):
        raise ValueError(f"CLI exit and verdict disagree in {folder}")
    return report

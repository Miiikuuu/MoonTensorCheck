# SPDX-License-Identifier: Apache-2.0
"""Recheck captured CPU outputs with the CLI and Python's standard library."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from gate import compare_saved


@dataclass(frozen=True)
class Case:
    atol: float
    first_failure: str
    shapes: dict[str, list[int]]

    @property
    def exact(self):
        return ("labels",) if "labels" in self.shapes else ()


CASES = {
    "sklearn-onnx": Case(1e-6, "probabilities", {"labels": [30], "probabilities": [30, 3]}),
    "xgboost": Case(2e-6, "probability", {"probability": [72], "margin": [72]}),
    "scipy-opencv": Case(0.0, "dx", {"dx": [16, 8, 8], "dy": [16, 8, 8]}),
    "opencv-mnist": Case(1e-4, "scores", {"scores": [11, 10], "labels": [11]}),
}


def check_verdict(folder, case, report):
    wanted = None if folder.name == "baseline" else case.first_failure
    if report["passed"] != (wanted is None) or report.get("first_failure") != wanted:
        raise ValueError(f"Unexpected verdict in {folder}")
    for side in ("reference", "actual"):
        shapes = {item["name"]: item[side]["shape"] for item in report["checks"]}
        if shapes != case.shapes:
            raise ValueError(f"Unexpected {side} shapes in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Parent of the case directories")
    parser.add_argument("--mtc", required=True, type=Path)
    parser.add_argument("--case", choices=CASES, help="Replay just one case")
    args = parser.parse_args()
    for name in [args.case] if args.case else CASES:
        case = CASES[name]
        for mode in ("baseline", "control"):
            folder = args.root / name / mode
            report = compare_saved(args.mtc.resolve(), folder, atol=case.atol, exact=case.exact)
            check_verdict(folder, case, report)
            if report != json.loads((folder / "report.json").read_bytes()):
                raise ValueError(f"The CLI report changed in {folder}")
            print(f"{name}/{mode}: reproduced {report.get('first_failure', 'PASS')}")


if __name__ == "__main__":
    main()

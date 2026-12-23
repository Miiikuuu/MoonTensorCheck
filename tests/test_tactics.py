# SPDX-License-Identifier: Apache-2.0

"""Offline replay inspection requires neither the SDK nor a GPU."""

import json
import tempfile
import unittest
from pathlib import Path

from cli_support import invoke


def replay(choice, stride=1):
    io = {
        "dtype": "DataType.FLOAT",
        "strides": [64, stride],
        "vectorized_dim": -1,
        "components_per_element": 1,
        "polygraphy_class": "TensorInfo",
    }
    return {
        "replay": {
            "relu": {
                "implementation": -(2**63),
                "tactic": choice,
                "inputs": [io],
                "outputs": [io],
                "polygraphy_class": "Algorithm",
            }
        },
        "polygraphy_class": "TacticReplayData",
    }


class TacticReplay(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in ("good", "bad"):
            (self.root / name).mkdir()

    def write(self, path, choice, stride=1):
        path = self.root / path
        path.write_text(json.dumps(replay(choice, stride)))
        return path

    def test_round_trip_and_diff_include_layout_and_exact_i64(self):
        good = self.write("good/ref.json", 2**60)
        self.write("bad/same.json", 2**60)
        self.write("bad/layout.json", 2**60, 2)
        self.write("bad/changed.json", 2**60 + 1)
        self.write("bad/duplicate.json", 2**60 + 1)
        (self.root / "bad/log.json").write_text("{}")
        copy = invoke("inspect", "tactics", good, "--json")
        self.assertEqual(copy.returncode, 0, copy.stderr)
        self.assertEqual(json.loads(copy.stdout), replay(2**60))
        diff = invoke("inspect", "diff-tactics", "--dir", self.root, "--json")
        self.assertEqual(diff.returncode, 0, diff.stderr)
        data = json.loads(diff.stdout)
        self.assertEqual((data["good_files"], data["bad_files"]), (1, 4))
        self.assertEqual([a["tactic"] for a in data["candidates"]["relu"]], [2**60 + 1, 2**60])
        text = invoke("inspect", "diff-tactics", "--good", good, "--bad", good)
        self.assertIn("suspect_layers=0", text.stdout)

    def test_invalid_documents_and_empty_directories_are_errors(self):
        bad = self.write("bad/invalid.json", 2**63)
        for args in [
            ["tactics", bad],
            ["diff-tactics", "--dir", self.root],
            ["diff-tactics", "--good", self.root / "bad", "--bad", bad],
            ["diff-tactics", "--good", bad, "--good", bad],
        ]:
            with self.subTest(args=args):
                self.assertEqual(invoke("inspect", *args).returncode, 2)


if __name__ == "__main__":
    unittest.main()

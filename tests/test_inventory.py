# SPDX-License-Identifier: Apache-2.0
"""Cross-check the bilingual inventory against the installed, pinned Polygraphy."""

import json
import re
import subprocess
import sys
import unittest

from cli_support import ROOT, invoke


class PolygraphyInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Polygraphy sets up global argument groups. Keep it out of other parity tests.
        result = subprocess.run(
            [sys.executable, ROOT / "tests/polygraphy_inventory.py", "--json"],
            capture_output=True,
            text=True,
            check=True,
            timeout=45,
        )
        cls.report = json.loads(result.stdout)
        guide = (ROOT / "docs/POLYGRAPHY_COVERAGE.md").read_text(encoding="utf8")
        cls.guides = guide.split("## 简体中文\n")
        cls.leaves = {k for k, info in cls.report["commands"].items() if info["leaf"]}

    def test_every_leaf_has_a_cli_help_entry(self):
        self.assertEqual(self.report["polygraphy"], "0.53.6")
        self.assertEqual(len(self.leaves), 31)
        self.assertEqual(len(self.report["commands"]) - len(self.leaves), 8)
        for name in sorted(self.leaves):
            with self.subTest(command=name):
                result = invoke(*name.split(), "--help")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertRegex(
                    result.stdout, rf"\bmoontensorcheck {re.escape(name)}(?![\w-])"
                )

    def test_tensor_rt_alias_tables_match_the_upstream_actions(self):
        commands = self.report["commands"]
        self.assertIn(["--convert-to", "--display-as"], commands["inspect model"]["options"])
        options = {frozenset(flags) for flags in commands["run"]["options"]}
        guide = (ROOT / "docs/TENSORRT.md").read_text(encoding="utf8")
        rows = r"^\| `(--[\w-]+)` \| `(--[\w-]+)` \|$"
        english, chinese = guide.split("## 简体中文\n")
        aliases = re.findall(rows, english, re.MULTILINE)
        self.assertEqual(len(aliases), 6)
        self.assertEqual(aliases, re.findall(rows, chinese, re.MULTILINE))
        for pair in aliases:
            self.assertIn(frozenset(pair), options)

    def test_each_guide_links_the_same_behavior_tests_and_source_areas(self):
        self.assertEqual(len(self.guides), 2)
        areas = self.report["exports"]
        self.assertEqual(len(areas), 17)
        self.assertEqual(sum(map(len, areas.values())), 210)
        evidence = []
        for text in self.guides:
            rows = re.findall(
                r"^\| `([^`]+)` \| [^|]+ \| \[[^]]+\]\((\.\./tests/[^)]+\.py)\) \|$",
                text,
                re.MULTILINE,
            )
            self.assertCountEqual([name for name, _ in rows], self.leaves)
            for name, link in rows:
                with self.subTest(command=name, link=link):
                    path = (ROOT / "docs" / link).resolve()
                    self.assertTrue(path.is_relative_to(ROOT / "tests"))
                    self.assertIn("def test_", path.read_text(encoding="utf8"))
            evidence.append(dict(rows))
            counts = re.findall(r"^\| `([^`]+)` \| (\d+) \|", text, re.MULTILINE)
            self.assertCountEqual(counts, [(k, str(len(v))) for k, v in areas.items()])
        self.assertEqual(evidence[0], evidence[1])

    def test_unmatched_options_are_current_in_both_languages(self):
        self.assertEqual(len(self.report["long_options"]), 277)
        groups = self.report["unmatched_groups"]
        self.assertEqual(len(groups), 29)
        missing = self.report["unmatched_spellings"]
        self.assertEqual(len(missing), 32)
        grouped = [name for group in groups for name in group]
        self.assertCountEqual(grouped, missing)
        for guide in self.guides:
            # Only unmatched options occur as standalone long names in table cells.
            rows = "\n".join(line for line in guide.splitlines() if line.startswith("| "))
            flags = r"`(--[a-z0-9-]+)`"
            self.assertCountEqual(re.findall(flags, rows), grouped)

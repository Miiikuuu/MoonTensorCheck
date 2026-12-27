# SPDX-License-Identifier: Apache-2.0
"""Check the project guides and local links without a network connection."""

import re
import unittest
from functools import cache
from urllib.parse import unquote, urlsplit

from cli_support import ROOT


@cache
def prose(file):
    text = file.read_text(encoding="utf8")
    return re.sub(r"^```[^\n]*\n.*?^```\s*$", "", text, flags=re.MULTILINE | re.DOTALL)


@cache
def anchors(file):
    names = set()
    for heading in re.findall(r"^#{1,6} +(.+)$", prose(file), re.MULTILINE):
        base = re.sub(r"[^\w -]", "", heading.strip().lower()).replace(" ", "-")
        name = base
        index = 0
        while name in names:
            index += 1
            name = f"{base}-{index}"
        names.add(name)
    return names


class Guides(unittest.TestCase):
    def test_local_links(self):
        for file in [
            ROOT / "README.md",
            ROOT / "README.mbt.md",
            ROOT / "CHANGELOG.md",
            ROOT / "CONTRIBUTING.md",
            ROOT / "benchmarks/README.md",
            ROOT / "examples/integrations/README.md",
            *sorted((ROOT / "docs").glob("*.md")),
        ]:
            for ref in re.findall(r"\]\(([^()\s]+)\)", prose(file)):
                link = urlsplit(ref)
                if link.netloc or link.scheme:
                    continue
                with self.subTest(guide=file.relative_to(ROOT), target=ref):
                    dest = (file.parent / unquote(link.path)).resolve() if link.path else file
                    self.assertTrue(dest.is_relative_to(ROOT))
                    self.assertTrue(dest.exists(), ref)
                    if link.fragment and dest.suffix == ".md":
                        self.assertIn(unquote(link.fragment), anchors(dest))

    def test_migration_tables_keep_all_verification_links_visible(self):
        en, zh = prose(ROOT / "docs/MIGRATION.md").split("## 简体中文\n")
        stages = []
        for text in (en, zh):
            rows = [line for line in text.splitlines() if line.startswith("| ")]
            self.assertGreater(len(rows), 2)
            for row in rows:
                self.assertEqual(row.count("|"), 4, row)
            stages.append(re.findall(r"^\| (v[\d.]+)", text, re.MULTILINE))
        self.assertTrue(stages[0])
        self.assertEqual(stages[0], stages[1])

    def test_bilingual_model_guides(self):
        doc = prose(ROOT / "README.md")
        en = doc.split("### Model tools\n", 1)[1].split("\n### ", 1)[0]
        zh = doc.split("### 模型工具\n", 1)[1].split("\n### ", 1)[0]
        paths = r"\]\(([^()#]+)(?:#[^()]+)?\)"
        self.assertGreaterEqual(len(re.findall(paths, en)), 12)
        self.assertCountEqual(re.findall(paths, en), re.findall(paths, zh))

    def test_example_commands_match_in_both_languages(self):
        for guide in ["examples/integrations/README.md", "docs/DEVICES.md"]:
            with self.subTest(guide=guide):
                text = (ROOT / guide).read_text(encoding="utf8")
                english, chinese = text.split("## 简体中文\n")
                commands = r"^```(?:sh|python)\n(.*?)^```$"
                blocks = re.findall(commands, english, re.MULTILINE | re.DOTALL)
                self.assertTrue(blocks)
                self.assertEqual(
                    blocks, re.findall(commands, chinese, re.MULTILINE | re.DOTALL)
                )

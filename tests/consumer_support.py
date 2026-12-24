# SPDX-License-Identifier: Apache-2.0
"""Build documented APIs in a separate module using the checked-out library."""

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from cli_support import ROOT


def blocks(markdown, language=r"\w+"):
    return re.findall(rf"\x60{{3}}{language}\n(.*?)\n\x60{{3}}", markdown, re.DOTALL)


def dependency():
    version = re.search(
        r'^version = "([^"]+)"', (ROOT / "moon.mod").read_text(encoding="utf8"), re.M
    )[1]
    return f'"Miiikuuu/moon_tensor_check@{version}"'


def run_consumer(package, functions, checks):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        consumer = work / "consumer"
        consumer.mkdir()
        (consumer / "moon.mod").write_text(
            f'name = "examples/consumer"\nversion = "0.1.0"\nimport {{ {dependency()}, }}\n',
            encoding="utf8",
        )
        (consumer / "moon.pkg").write_text(package, encoding="utf8")
        (consumer / "examples.mbt").write_text("\n\n".join(functions), encoding="utf8")
        (consumer / "examples_wbtest.mbt").write_text(checks, encoding="utf8")
        # Keep all generated files in the temporary directory, even if TMPDIR
        # lives inside a larger MoonBit module.
        members = [os.path.relpath(ROOT, work), "./consumer"]
        (work / "moon.work").write_text(
            f"members = {json.dumps(members, ensure_ascii=False)}\n", encoding="utf8"
        )
        subprocess.run(
            ["moon", "test", "-j", "1", "consumer", "--target", "native", "--deny-warn"],
            cwd=work,
            check=True,
            timeout=120,
        )

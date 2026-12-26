# SPDX-License-Identifier: Apache-2.0
"""Read only the data block from a generated viewer, without running its script."""

import json
import re


def payload(path):
    html = path.read_text(encoding="utf8")
    blocks = re.findall(
        r'<script type="application/json" id="model">(.*?)</script>', html, re.S
    )
    if len(blocks) != 1:
        raise AssertionError("expected exactly one model payload")
    return json.loads(blocks[0])

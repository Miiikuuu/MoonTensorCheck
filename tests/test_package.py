# SPDX-License-Identifier: Apache-2.0
"""Exercise rejection paths of the package verification step without publishing."""

import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from verify_package import check_version, extract_verified


class PackageChecks(unittest.TestCase):
    def test_compiler_floor(self):
        for version in ["v1.0.0-rc3+59b6157b9 (2026-12-22)", "1.0.0-rc10", "1.0.0", "v1.1.0"]:
            with self.subTest(version=version):
                check_version(version)
        for version in ["", "moon 0.1", "v0.99.1", "v1.0.0-beta.1", "v1.0.0-rc2+abc"]:
            with self.subTest(version=version), self.assertRaises(ValueError):
                check_version(version)

    def test_incomplete_unexpected_and_modified_entries_fail_before_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            dest = work / "extracted"
            archive = work / "test.zip"
            (work / "moon.mod").write_bytes(b"module")
            for content in [{}, {"moon.mod": b"module", "cache": b"x"}, {"moon.mod": b"old"}]:
                with self.subTest(entries=content):
                    with ZipFile(archive, "w") as package:
                        for name, data in content.items():
                            package.writestr(name, data)
                    with self.assertRaises(ValueError):
                        extract_verified(archive, work, {"moon.mod"}, dest)
                    self.assertFalse(dest.exists())

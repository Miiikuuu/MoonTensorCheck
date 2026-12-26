# SPDX-License-Identifier: Apache-2.0
"""Test an independent MoonBit consumer against pinned Mooncakes packages."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# Mooncakes checksums, including the transitive dependencies of linear-algebra.
PACKAGES = {
    "Luna-Flow/linear-algebra/0.5.3": "f31ef5949306d716a8dd094e7bf2cc0c3f79f278bf8374ed74df0c40a872949e",
    "Luna-Flow/arithmetic/0.5.2": "7f8ad736bce35fb5eb292f7ac0691f8f8bea4f7720a8615980511fb6ffb02ca8",
    "Luna-Flow/luna-generic/0.4.0": "70806ca3ff63f1fca93aca786d4924fe9d4df9696bf999f60272d3a121dc8f6c",
    "Kaida-Amethyst/math/0.1.21": "c8c0970c1f6337c4a674ec35c3e79605c249c25b1487d27fce522cc60777b88b",
    "moonbitlang/x/0.5.7": "d5e7689cea0fcb56c69b2cd70cd3fe80d08a50a618689bfcd15ab7f5d8367ddc",
}


def download(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                return response.read(2_000_000)
        except (URLError, TimeoutError) as error:
            if attempt == 2:
                raise SystemExit(f"Could not download {url}: {error}") from error
            time.sleep(2**attempt)


def stage(package, digest, cache, work, offline):
    archive = cache / f"{package.replace('/', '-')}.zip"
    if not archive.exists():
        if offline:
            raise SystemExit(f"Missing offline archive: {archive}")
        url = f"https://download.mooncakes.io/user/{package}.zip"
        data = download(url)
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"SHA-256 mismatch for {url}")
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            staged = Path(tmp) / archive.name
            staged.write_bytes(data)
            staged.replace(archive)
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise SystemExit(f"SHA-256 mismatch for {archive}")
        source.seek(0)
        with ZipFile(source) as z:
            z.extractall(work / archive.stem)
    return f"./{archive.stem}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "target/luna-flow")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        consumer = work / "consumer"
        consumer.mkdir()
        for name in ["moon.mod", "moon.pkg", "matrix_wbtest.mbt"]:
            shutil.copyfile(HERE / name, consumer / name)
        members = [os.path.relpath(ROOT, work), "./consumer"]
        for package, digest in PACKAGES.items():
            members.append(stage(package, digest, args.cache, work, args.offline))
        (work / "moon.work").write_text(
            f"members = {json.dumps(members, ensure_ascii=False)}\n", encoding="utf8"
        )
        # Upstream packages still use syntax deprecated by MoonBit 1.0.
        subprocess.run(
            ["moon", "test", "-j", "1", "consumer", "--target", "native"],
            cwd=work,
            check=True,
            timeout=180,
        )


if __name__ == "__main__":
    main()

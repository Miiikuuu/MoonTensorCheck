# SPDX-License-Identifier: Apache-2.0
"""Verify the distributable module and run its quick start as a downstream user."""

import argparse
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from consumer_support import blocks, dependency

from cli_support import ROOT

MODULE = "Miiikuuu/moon_tensor_check"
GUIDE = "README.mbt.md"
DEVELOPMENT = {".github", "benchmarks", "docs", "examples", "tests"}


def check_version(banner):
    version = banner.strip().partition(" ")[0].removeprefix("v")
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(-[^+]+)?(?:\+.+)?", version)
    if match:
        release = tuple(map(int, match.groups()[:3]))
        stage = match[4]
        if release > (1, 0, 0) or (
            release == (1, 0, 0)
            and (not stage or (re.fullmatch(r"-rc\d+", stage) and int(stage[3:]) >= 3))
        ):
            return
    raise ValueError(f"expected moonc v1.0.0-rc3 or newer, found {banner!r}")


def shipped(path):
    """Only module inputs belong in the archive, including native and embedded sources."""
    if len(path.parts) > 1:
        return path.parts[0] not in DEVELOPMENT
    return path.name in {"LICENSE", "NOTICE", GUIDE, "moon.mod", "moon.pkg"} or path.suffix in {
        ".mbt",
        ".mbti",
    }


def extract_verified(archive, source, expected, dest):
    with zipfile.ZipFile(archive) as package:
        names = package.namelist()
        missing, extra = expected.difference(names), set(names).difference(expected)
        if not names:
            raise ValueError("empty archive, use a temporary directory outside ignored trees")
        if missing or extra or len(names) != len(expected):
            raise ValueError(
                f"unexpected archive contents, missing={sorted(missing)[:5]}, "
                f"extra={sorted(extra)[:5]}, duplicates={len(names) - len(set(names))}"
            )
        for name in names:
            if package.read(name) != (source / name).read_bytes():
                raise ValueError(f"archive changed {name}")
        package.extractall(dest)
    print(f"Verified {len(expected)} files in {archive.name} ({archive.stat().st_size} bytes)")


def package(work):
    source, extracted = work / "source", work / "module"
    # Limit the clean staging tree to Git's file list, even in a developer checkout
    # with local credentials, SDK builds or large model captures.
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    expected = set()
    for name in tracked.decode().split("\0"):
        if not name:
            continue
        path = Path(name)
        if path.name not in {".moonignore", ".gitignore"} and not shipped(path):
            continue
        if (ROOT / path).is_symlink():
            raise ValueError(f"unexpected symbolic link {name}")
        (source / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, source / path)
        if shipped(path):
            expected.add(name)
        if path.name == "moon.pkg":
            # Dependencies cannot rely on running pre-build scripts. Ship
            # each declared embed output generated in the clean tree.
            outputs = re.findall(
                r'"output"\s*:\s*"([\w.-]+\.generated\.mbt)"',
                (source / path).read_text(encoding="utf8"),
            )
            expected.update((path.parent / output).as_posix() for output in outputs)
    # Ensure the archive rules also work in a populated checkout.
    required = {
        "LICENSE",
        "NOTICE",
        "vendor/onnxruntime/LICENSE",
        GUIDE,
        "moon.mod",
        "moon.pkg",
    }
    if missing := required - expected:
        raise ValueError(f"missing distribution files {sorted(missing)}")
    for name in ["target/log.txt", "examples/sample.json", "backend/trt/bridge.so"]:
        probe = source / name
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.touch(exist_ok=False)
    # Give the copy its own repository boundary. A TMPDIR under an ignored
    # directory in a parent repository can otherwise yield an empty ZIP.
    subprocess.run(["git", "init", "--quiet", "--template="], cwd=source, check=True)
    subprocess.run(["moon", "package"], cwd=source, check=True, timeout=180)
    (archive,) = (source / "_build/publish").glob("*.zip")
    extract_verified(archive, source, expected, extracted)
    shutil.rmtree(source)
    return extracted


def verify_cli(work, published):
    binary_dir = work / "bin"
    binary_dir.mkdir()
    source = "./module/cmd/moontensorcheck"
    if published:
        version = dependency().strip('"').split("@")[1]
        source = f"{MODULE}/cmd/moontensorcheck@{version}"
    subprocess.run(
        ["moon", "install", "--bin", binary_dir, source], cwd=work, check=True, timeout=300
    )
    binary = binary_dir / "moontensorcheck"
    subprocess.run(
        [binary, "--help"], cwd=work, check=True, stdout=subprocess.DEVNULL, timeout=15
    )
    subprocess.run(
        ["bash", "examples/review.sh", "--cli", binary],
        cwd=ROOT,
        check=True,
        timeout=30,
    )


def run_example(work, published, install_cli=False):
    library = ROOT if published else package(work)
    if install_cli:
        verify_cli(work, published)
    guide = (library / GUIDE).read_text(encoding="utf8")
    (imports,) = blocks(guide, "text")
    (test,) = blocks(guide, "mbt check")
    consumer = work / "consumer"
    consumer.mkdir()
    manifest = 'name = "examples/scores"\nversion = "0.1.0"\n'
    if not published:
        (work / "moon.work").write_text(
            'members = ["./module", "./consumer"]\n', encoding="utf8"
        )
        manifest += f"import {{ {dependency()}, }}\n"
    (consumer / "moon.mod").write_text(manifest, encoding="utf8")
    (consumer / "moon.pkg").write_text(imports, encoding="utf8")
    (consumer / "scores_test.mbt").write_text(test, encoding="utf8")
    if published:
        subprocess.run(["moon", "add", MODULE], cwd=consumer, check=True, timeout=180)
        if dependency() not in (consumer / "moon.mod").read_text(encoding="utf8"):
            raise ValueError(f"expected the published version {dependency()}")
    subprocess.run(
        ["moon", "test", "-j", "1", ".", "--target", "native", "--deny-warn"],
        cwd=consumer,
        check=True,
        timeout=180,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--published", action="store_true", help="install the latest module from Mooncakes"
    )
    parser.add_argument(
        "--install-cli", action="store_true", help="install the CLI and check all review cases"
    )
    args = parser.parse_args()
    compiler = subprocess.check_output(["moonc", "-v"], text=True, stderr=subprocess.STDOUT)
    check_version(compiler)
    print(f"moonc {compiler.strip()}", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        run_example(Path(directory), args.published, args.install_cli)


if __name__ == "__main__":
    main()

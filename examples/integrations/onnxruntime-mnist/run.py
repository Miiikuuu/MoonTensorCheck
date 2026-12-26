# SPDX-License-Identifier: Apache-2.0
"""Stage a verified subset of ONNX Runtime and run its MNIST regression locally."""

import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ORT_REV = "fab30a46491a40f5e4c968b80e8a59acbbb91b53"
ZOO_REV = "c5cae0f1942c8d7727372c7b1f6b485aa39e4421"
ORT = f"https://raw.githubusercontent.com/microsoft/onnxruntime/{ORT_REV}/tools/python"
ZOO = f"https://media.githubusercontent.com/media/onnx/models/{ZOO_REV}"
DATA = "https://storage.googleapis.com/cvdf-datasets/mnist"
FILES = {
    "LICENSE": (
        None,
        "2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c",
    ),
    "ort_test_dir_utils.py": (
        f"{ORT}/ort_test_dir_utils.py",
        "460a4662d4a00bdb7b65f4cb16b74a380bf4b5414347af96ec21d26649ce2af4",
    ),
    "onnx_test_data_utils.py": (
        f"{ORT}/onnx_test_data_utils.py",
        "6cfdc020a4e797514f205b7b6c947d1bcfa47b67c2ae2071319b162fdf5c2607",
    ),
    "mnist-12.tar.gz": (
        f"{ZOO}/validated/vision/classification/mnist/model/mnist-12.tar.gz",
        "a53a59dcaca8804a0f6dfda9a3cf2e082979589391dbde73640b60684f1d24e9",
    ),
    "t10k-images-idx3-ubyte.gz": (
        f"{DATA}/t10k-images-idx3-ubyte.gz",
        "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    ),
    "t10k-labels-idx1-ubyte.gz": (
        f"{DATA}/t10k-labels-idx1-ubyte.gz",
        "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    ),
}


def download(url):
    for attempt in range(3):
        try:
            print(f"Fetching {url}", flush=True)
            with urlopen(url, timeout=45) as response:
                return response.read(2_000_000)
        except (URLError, TimeoutError) as error:
            transient = not isinstance(error, HTTPError) or error.code in {
                429,
                500,
                502,
                503,
                504,
            }
            if not transient or attempt == 2:
                raise SystemExit(f"Could not download {url}: {error}") from error
            time.sleep(2**attempt)


def stage(cache, root, offline):
    tools = root / "onnxruntime/tools/python"
    tools.mkdir(parents=True)
    for name, (url, digest) in FILES.items():
        cached = cache / name
        if url is None:
            data = (HERE / "LICENSE.onnxruntime").read_bytes()
        elif cached.is_file():
            with cached.open("rb") as stream:
                data = stream.read(2_000_000)
        elif offline:
            raise SystemExit(f"Missing offline input: {cached}")
        else:
            data = download(url)
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"SHA-256 mismatch for {name}. Check the source and {cached}.")
        if url and not cached.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                staged = Path(tmp) / name
                staged.write_bytes(data)
                staged.replace(cached)
        if name == "LICENSE":
            destination = root / "onnxruntime"
        elif name.endswith(".py"):
            destination = tools
        else:
            destination = root
        (destination / name).write_bytes(data)

    with tarfile.open(root / "mnist-12.tar.gz", "r:gz") as archive:
        for name in [
            "mnist-12.onnx",
            "test_data_set_0/input_0.pb",
            "test_data_set_0/output_0.pb",
        ]:
            output = root / "mnist-12" / name
            output.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(f"mnist-12/{name}") as source:
                output.write_bytes(source.read())

    subprocess.run(
        ["patch", "--batch", "--fuzz=0", "-p1", "-i", HERE / "ort-output-check.patch"],
        cwd=root / "onnxruntime",
        check=True,
        timeout=15,
    )
    shutil.copyfile(HERE / "mnist.py", tools / "mnist.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtc", type=Path, required=True, help="Path to the native CLI")
    parser.add_argument("--work", type=Path, default=Path("target/onnxruntime-mnist"))
    parser.add_argument(
        "--offline", action="store_true", help="Use only verified cached inputs"
    )
    args = parser.parse_args()
    binary = args.mtc.resolve(strict=True)
    cache = args.work.resolve() / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=cache.parent, prefix="run-"))
    print(f"Run directory: {root}", flush=True)
    stage(cache, root, args.offline)
    return subprocess.run(
        [sys.executable, "-B", "onnxruntime/tools/python/mnist.py", binary],
        cwd=root,
        check=False,
        timeout=180,
    ).returncode


if __name__ == "__main__":
    sys.exit(main())

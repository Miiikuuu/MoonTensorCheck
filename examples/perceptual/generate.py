# SPDX-License-Identifier: Apache-2.0
"""Generate two RGB images and a two-iteration Polygraphy run for the CLI."""

import sys
from pathlib import Path

import numpy as np
from polygraphy.comparator import RunResults


def generate(folder):
    folder.mkdir(parents=True, exist_ok=True)
    row, col = np.indices((96, 128))
    rgb = np.stack([2 * col, 2 * row, 64 + 96 * ((row // 8 + col // 8) % 2)], axis=-1)
    image = rgb.astype(np.uint8)
    shifted = np.roll(image, 1, axis=1)
    np.save(folder / "reference.npy", image)
    np.save(folder / "shifted.npy", shifted)
    results = RunResults()
    results.add([{"frame": image}] * 2, runner_name="reference")
    results.add([{"frame": image}, {"frame": shifted}], runner_name="candidate")
    results.save(str(folder / "runs.json"))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))

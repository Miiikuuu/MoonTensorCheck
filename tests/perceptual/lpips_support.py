# SPDX-License-Identifier: Apache-2.0
"""Use the real Polygraphy comparator with its AlexNet 0.1 model loaded offline."""

import sys
import tempfile
import warnings
from pathlib import Path

import lpips
import torch
from polygraphy.comparator import PerceptualMetricsCompareFunc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/perceptual"))
import prepare  # noqa: E402


def oracle(threshold=None):
    # Polygraphy tries to fetch a different backbone when PyTorch rejects
    # LPIPS's bundled legacy checkpoint. Repackage only those verified bytes.
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / prepare.ALEXNET
    prepare.verified(checkpoint, prepare.ALEXNET_SHA).close()
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        path = Path(tmp, "linear.pt")
        torch.save(prepare.linear_weights(), path)
        warnings.filterwarnings("ignore", category=UserWarning, module="torchvision.models")
        model = lpips.LPIPS(net="alex", version="0.1", model_path=path, verbose=False)
    compare = PerceptualMetricsCompareFunc(lpips_threshold=threshold)
    compare._torch = torch
    compare._lpips_model = model.eval()
    compare._lpips_initialized = True
    return compare

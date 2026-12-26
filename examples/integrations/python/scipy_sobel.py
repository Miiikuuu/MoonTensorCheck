# SPDX-License-Identifier: Apache-2.0
"""Move an image preprocessing step from SciPy to OpenCV."""

import cv2
import numpy as np
from scipy import ndimage
from sklearn.datasets import load_digits


def run(folder):
    cv2.setNumThreads(1)
    images = load_digits().images[:16].astype(np.float32)
    np.save(folder / "images.npy", images)
    expected = {
        name: np.stack([ndimage.sobel(image, axis=axis, mode="mirror") for image in images])
        for name, axis in [("dx", 1), ("dy", 0)]
    }

    def gradients(border):
        return {
            name: np.stack(
                [
                    cv2.Sobel(image, cv2.CV_32F, dx, dy, ksize=3, borderType=border)
                    for image in images
                ]
            )
            for name, dx, dy in [("dx", 1, 0), ("dy", 0, 1)]
        }

    # Repeating the outermost pixel changes the border but leaves the interior intact.
    return expected, gradients(cv2.BORDER_REFLECT_101), gradients(cv2.BORDER_REFLECT)

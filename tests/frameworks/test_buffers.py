# SPDX-License-Identifier: Apache-2.0
"""Exercise the multi-frame protocol with shared memory enabled and disabled."""

import json

import numpy as np
from fw_support import FrameworkCase, report


class TensorBuffers(FrameworkCase):
    def test_alignment_mixed_widths_retained_inputs_and_independent_outputs(self):
        model = self.root / "retain.py"
        model.write_text("""
import torch
INPUT_METADATA={"inputs":[
    {"name":"x","dtype":"float32","shape":["N"]},
    {"name":"a","dtype":"float64","shape":["N"]},
    {"name":"z","dtype":"int16","shape":["N"]},
]}
OUTPUT_NAMES=["previous","current","other","i16"]
class Store(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.prev=None
    def forward(self,x,a,z):
        old=self.prev
        self.prev=x
        return x if old is None else old,x,a,z
def load_model():
    return Store()
""")
        feeds = self.root / "feeds"
        feeds.mkdir()
        count = 16387
        x = np.arange(count, dtype="f") / 2
        a = np.arange(count, dtype="d") / 7
        z = np.arange(count, dtype="int16")
        for i in range(3):
            np.savez(feeds / f"{i}.npz", x=x + i, a=a + i, z=z + i)
        for mode in ("0", "1"):
            with self.subTest(shared=mode):
                path = self.root / f"saved-{mode}.json"
                report(
                    "run",
                    "--pyt",
                    model,
                    "--load-inputs",
                    feeds,
                    "--save-outputs",
                    path,
                    "--validate",
                    env={"MTC_WORKER_SHM": mode},
                )
                result = json.loads(path.read_text())
                steps = result["runners"][0]["iterations"]
                self.assertEqual(len(steps), 3)
                for i, step in enumerate(steps):
                    expected = [x + max(0, i - 1), x + i, a + i, z + i]
                    for value, port in zip(expected, step["outputs"]["tensors"], strict=True):
                        self.assertEqual(port["shape"], [count])
                        self.assertEqual(port["dtype"], value.dtype.name)
                        np.testing.assert_array_equal(port["data"], value)

# SPDX-License-Identifier: Apache-2.0
"""Trusted PyTorch programs, tensor contracts and worker lifetime."""

import json
import sys

import numpy as np
from fw_support import EXACT, FACTORY, FrameworkCase, invalid, invoke, report


class PyTorch(FrameworkCase):
    def test_inspect_cached_replay_stream_and_regression(self):
        meta = self.root / "metadata.json"
        args = ["--pyt", FACTORY]
        info = report("inspect", "model", *args, "--save-input-metadata", meta)
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["outputs"], ["y", "sum"])
        self.assertEqual(json.loads(meta.read_text())["inputs"], info["inputs"])
        self.assertEqual(info["inputs"][0]["shape"], ["batch", 2])
        result = report(
            "run",
            self.reference,
            *args,
            "--dim",
            "batch",
            "7",
            "--iterations",
            "4",
            "--range",
            "-2",
            "2",
            "--warm-up",
            "2",
            "--save-inputs",
            self.inputs,
            "--save-outputs",
            self.outputs,
            "--polygraphy",
            *EXACT,
        )
        self.matched(result, 4)
        self.assertEqual(result["pairs"][0]["actual"], "pyt-1")
        from polygraphy.comparator import RunResults

        runs = RunResults.load(str(self.outputs))
        self.assertEqual(len(runs["pyt-1"]), 4)
        for left, right in zip(runs["onnxrt-0"], runs["pyt-1"], strict=True):
            self.assertGreater(right.runtime, 0)
            for key in ("y", "sum"):
                np.testing.assert_array_equal(left[key], right[key])
        replay = [
            "run",
            self.reference,
            *args,
            "--load-inputs",
            self.inputs,
            "--stream",
            *EXACT,
        ]
        self.matched(report(*replay), 4)
        replay[1] = self.changed
        failed = report(*replay, "--fail-fast", status=1)
        self.assertEqual(failed["first_failure"], "y")
        self.assertFalse(failed["passed"])

    def test_multiple_criteria_do_not_repeat_inference(self):
        calls = self.root / "calls.txt"
        factory = self.root / "counted.py"
        factory.write_text(
            FACTORY.read_text()
            + f"""
from pathlib import Path

def count_call(module, inputs, outputs):
    with Path({str(calls)!r}).open("a") as log:
        print("forward", file=log)

def counted():
    model = Positive()
    model.register_forward_hook(count_call)
    return model
"""
        )
        for mode, count in (
            (["--warm-up", "1"], 4),
            (["--stream"], 3),
            (["--use-subprocess", "--warm-up", "1"], 4),
        ):
            calls.write_text("")
            result = report(
                "run",
                self.reference,
                "--pyt",
                factory,
                "--pyt-loader",
                "counted",
                "--iterations",
                "3",
                *mode,
                "--compare",
                "simple",
                "l2",
                "quality_metrics",
                *EXACT,
            )
            self.assertEqual(result["criteria"], ["simple", "l2", "psnr", "snr"])
            for comparison in result["comparisons"]:
                self.matched(comparison, 3)
            self.assertEqual(calls.read_text().splitlines(), ["forward"] * count)

    def test_serialized_programs_use_explicit_signatures(self):
        model = self.root / "trace.pt"
        exported = self.root / "model.pt2"
        invoke(
            sys.executable,
            "-c",
            "import sys,torch;sys.path.insert(0,sys.argv[1]);from torch_model import load_model;"
            "from torch.jit._trace import trace;from torch.jit._serialization import save;"
            "m=load_model().eval();x=torch.ones(4,2);save(trace(m,(x,)),sys.argv[2]);"
            "p=torch.export.export(m,(x,),dynamic_shapes={'x':{0:torch.export.Dim('batch',min=1,max=16)}});"
            "torch.export.save(p,sys.argv[3])",
            FACTORY.parent,
            model,
            exported,
        )
        for path in [model, exported]:
            self.check_serialized(path)

    def check_serialized(self, model):
        self.assertIn("TorchScript", invalid("run", "--pyt", model))
        meta = model.with_suffix(model.suffix + ".json")
        report("inspect", "model", self.reference, "--save-input-metadata", meta)
        result = report(
            "run",
            self.reference,
            "--pyt",
            model,
            "--pyt-input-metadata",
            meta,
            "--pyt-outputs",
            "y",
            "sum",
            "--name",
            "native",
            "--name",
            "script",
            "--iterations",
            "3",
            "--input-shapes",
            "x:[9,2]",
            "--range",
            "-1",
            "1",
            *EXACT,
        )
        self.matched(result, 3)
        self.assertEqual(result["pairs"][0]["actual"], "script")

    def test_name_binding_dictionary_outputs_persistence_and_eval(self):
        model = self.root / "factory with spaces.py"
        marker = self.root / "sessions"
        model.write_text("""
import torch
from pathlib import Path
INPUT_METADATA={"inputs":[{"name":n,"dtype":"float32","shape":[2,3]} for n in ["b","a"]]}
OUTPUT_NAMES=["count","diff","transposed","scalar","empty"]
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.i=0
    def forward(self,b,a):
        if self.training or torch.is_grad_enabled():
            raise AssertionError("missing eval or no_grad")
        self.i+=1
        return {"diff":a-b,"count":torch.tensor(self.i),"transposed":b.T,
                "empty":b[:0],"scalar":torch.tensor(True)}
def custom():
    print("factory log")
    with Path(__file__).with_name("sessions").open("a") as f:
        f.write("x")
    return Model()
""")
        payload = self.root / "sample.npz"
        a = np.arange(6, dtype="f").reshape(2, 3)
        np.savez(payload, a=a, b=a + 7)
        result = report(
            "run",
            "--pyt",
            model,
            "--pyt-loader",
            "custom",
            "--warm-up",
            "2",
            "--load-inputs",
            payload,
            "--load-inputs",
            payload,
            "--save-outputs",
            self.outputs,
        )
        self.assertEqual(marker.read_text(), "x")
        self.assertEqual(result, json.loads(self.outputs.read_text()))
        steps = result["runners"][0]["iterations"]
        for i, step in enumerate(steps):
            data = step["outputs"]["tensors"]
            self.assertEqual(
                [x["name"] for x in data], ["count", "diff", "transposed", "scalar", "empty"]
            )
            self.assertEqual(data[0]["shape"], [])
            self.assertEqual(data[0]["data"], [i + 3])
            self.assertEqual(data[1]["data"], [-7] * 6)
            self.assertEqual(data[2]["shape"], [3, 2])
            self.assertEqual(data[2]["data"], (a + 7).T.ravel().tolist())
            self.assertEqual(data[3]["dtype"], "bool")
            self.assertEqual(data[4]["shape"], [0, 3])
            self.assertEqual(data[4]["data"], [])

    def test_mixed_dtypes_and_single_tensor(self):
        model = self.root / "identity.py"
        model.write_text("""
import torch
INPUT_METADATA={"inputs":[{"name":"x","dtype":"float32","shape":[4]}]}
OUTPUT_NAMES=["one"]
def load_model():
    return torch.nn.Identity()
class Mixed(torch.nn.Module):
    def forward(self,x):
        return x.half(),x.bfloat16(),x.int(),x.bool(),x.double()
def mixed():
    return Mixed()
""")
        payload = self.root / "sample.npz"
        x = np.array([-1.5, 0, 2, 3.25], dtype="f")
        np.savez(payload, x=x)
        cmd = ["run", "--pyt", model, "--load-inputs", payload]

        def first(*args):
            return report(*cmd, *args)["runners"][0]["iterations"][0]["outputs"]["tensors"]

        self.assertEqual(first()[0]["data"], x.tolist())
        items = first(
            "--pyt-loader", "mixed", "--pyt-outputs", "half", "bf", "int", "bool", "double"
        )
        self.assertEqual(
            [t["dtype"] for t in items], ["float16", "bfloat16", "int32", "bool", "float64"]
        )
        self.assertEqual(items[1]["data"], x.tolist())
        self.assertEqual(items[2]["data"], [-1, 0, 2, 3])
        self.assertEqual(items[3]["data"], [1, 0, 1, 1])

    def test_bad_arity_inference_timeout_and_unavailable_interpreter(self):
        args = ["run", "--pyt", FACTORY, "--save-outputs", self.outputs]
        self.assertIn("output count", invalid(*args, "--pyt-outputs", "only"))
        missing = self.root / "missing"
        self.assertIn("could not start", invalid(*args, env={"MTC_PYT_PYTHON": str(missing)}))
        self.assertIn("timed out", invalid(*args, "--worker-timeout-ms", "1"))
        self.assertFalse(self.outputs.exists())

    def test_explicit_trust_and_validation_before_activation(self):
        script = self.root / "do not run.py"
        flag = self.root / "executed"
        script.write_text(f"from pathlib import Path;Path({str(flag)!r}).touch()")
        self.assertIn("error:", invalid("run", script))
        for options in [
            ["--pyt-device", "cpu"],
            ["--pyt", script, "--pyt-device", "bad"],
            ["--pyt", script, "--worker-timeout-ms", "0"],
            ["--pyt", script, "--pyt-outputs", "y", "y"],
            ["--pyt", script, "--pyt", script],
            ["--pyt", script, "--pluginref"],
            ["--pyt", script, "--onnx-outputs", "y"],
            ["--pyt", script, "--tf-outputs", "y"],
            ["--pyt", script, "--pyt-loader", "factory", "--threads", "1"],
        ]:
            invalid("run", *options)
        self.assertFalse(flag.exists())

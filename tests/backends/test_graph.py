# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
import subprocess
from unittest.mock import patch

import numpy as np
import onnx
from graph_support import FP, GraphCase, graph, node, polygraphy, port
from onnx import helper, numpy_helper


class GraphInspection(GraphCase):
    def test_repeated_opset_imports_only_pass_for_the_same_positive_version(self):
        for version in (17, 16, 0):
            with self.subTest(version=version):
                model = onnx.load(self.baseline)
                model.opset_import.append(helper.make_opsetid("", version))
                self.save(model, check=version == 17)
                same = version == 17
                result = self.report(
                    "check", "lint", self.model, "--static", status=0 if same else 1
                )
                self.assertIs(result["passed"], same)
                (issue,) = result["lint_entries"]
                self.assertIn("opset", issue["message"])
                self.assertEqual(issue["level"], "warning" if same else "exception")
                path = self.root / f"copy{version}.onnx"
                self.call(
                    "surgeon", "sanitize", self.model, "-o", path, status=0 if same else 2
                )
                self.assertEqual(path.exists(), same)
                if same:
                    self.assertEqual(onnx.load(path).opset_import, model.opset_import)

    def test_inspect_layers_attributes_and_weights_without_a_runtime(self):
        args = ["inspect", "model", self.changed, "--show", "layers", "attrs", "weights"]
        meta = self.root / "inputs.json"
        with patch.dict(os.environ, MTC_ONNXRUNTIME_LIBRARY=str(self.root / "missing")):
            text = self.call(*args)
            info = self.report(*args, "--save-input-metadata", meta)
            self.assertTrue(self.report("check", "lint", self.changed, "--static")["passed"])
        self.assertIn('float32["batch",2]', text)
        self.assertIn('"keepdims" (int) = 0', text)
        self.assertEqual(info["inputs"], json.loads(meta.read_text())["inputs"])
        self.assertEqual([n["op"] for n in info["nodes"]], ["Relu", "Add", "ReduceSum"])
        self.assertEqual(
            info["nodes"][-1]["attributes"], [{"name": "keepdims", "kind": "int", "value": 0}]
        )
        self.assertEqual(info["weights"][0]["shape"], [])
        self.assertEqual(info["weights"][0]["data"], [0.125])
        self.assertEqual(info["weights"][1]["data"], [1])
        self.assertEqual(
            info["outputs"],
            self.report("inspect", "model", self.changed, "--threads", "1")["outputs"],
        )

    def test_mixed_storage_and_integer_attribute_precision(self):
        example = onnx.load(self.baseline)
        expected = {}
        for dtype in [
            np.float32,
            np.float64,
            np.float16,
            np.int8,
            np.uint8,
            np.int16,
            np.uint16,
            np.int32,
            np.uint32,
            np.int64,
            np.uint64,
            np.bool_,
        ]:
            t = np.dtype(dtype)
            values = np.array([0, 1, -1 if t.kind in "if" else 1], dtype=dtype)
            for raw in (False, True):
                name = f"{t.name}_{raw}"
                if raw:
                    item = numpy_helper.from_array(values, name)
                else:
                    item = helper.make_tensor(
                        name, helper.np_dtype_to_tensor_dtype(t), values.shape, values
                    )
                example.graph.initializer.append(item)
                expected[name] = values
        attrs = {
            "integers": [-9223372036854775808, -2, 3, 9223372036854775807],
            "floats": [0.5, 0.125],
            "text": "输入",
            "strings": ["a", "b"],
            "epsilon": 0.5,
        }
        example.graph.node[0].attribute.extend(
            helper.make_attribute(k, v) for k, v in attrs.items()
        )
        self.save(example, check=False)
        info = self.report("inspect", "model", self.model, "--show", "weights")
        self.assertEqual({a["name"]: a["value"] for a in info["nodes"][0]["attributes"]}, attrs)
        for item in info["weights"][2:]:
            values = expected[item["name"]]
            self.assertEqual(item["dtype"], values.dtype.name)
            np.testing.assert_array_equal(item["data"], values.astype(np.float64))

    def test_external_weight_reference_is_descriptive_only(self):
        example = onnx.load(self.baseline)
        t = numpy_helper.from_array(np.array([1, 2], dtype=np.float32), "extras")
        onnx.external_data_helper.set_external_data(t, location="unavailable.bin")
        t.ClearField("raw_data")
        example.graph.initializer.append(t)
        self.save(example, check=False)
        info = self.report("inspect", "model", self.model, "--graph")
        self.assertEqual(info["initializers"][-1]["external_data"], "unavailable.bin")
        self.assertIn(
            "external", self.call("inspect", "model", self.model, "--show", "weights", status=2)
        )

    def test_viewer_treats_model_names_as_data(self):
        title = '图</script><b id="bad">text</b>'
        example = onnx.load(self.baseline)
        example.graph.name = title
        self.save(example)
        path = self.root / "view.html"
        self.call("inspect", "model", self.model, "--save-visual", path)
        html = path.read_text()
        self.assertNotIn(title, html)
        self.assertNotIn("innerHTML", html)
        payload = re.search(
            '<script type="application/json" id="model">(.*?)</script>', html, re.DOTALL
        )
        self.assertEqual(json.loads(payload.group(1))["name"], title)
        script = re.search("<script>(.*?)</script>", html, re.DOTALL).group(1)
        subprocess.run(["node", "--check"], input=script, text=True, check=True)
        self.call("inspect", "model", self.model, "--save-visual", path, status=2)
        self.assertEqual(html, path.read_text())

    def test_unknown_rank_differs_from_unknown_extent(self):
        example = graph(
            [node("Identity", ["x"], ["y"])], [port("x", FP, [None, 0])], [port("y", FP, None)]
        )
        self.save(example, check=False)
        info = self.report("inspect", "model", self.model, "--graph")
        self.assertEqual(info["inputs"][0]["shape"], [-1, 0])
        self.assertNotIn("shape", info["outputs"][0])
        self.assertFalse(
            self.report("check", "lint", self.model, "--static", status=1)["passed"]
        )


class GraphLint(GraphCase):
    def test_positive_and_negative_verdict_match_polygraphy(self):
        graph_data = onnx.load(self.baseline)
        graph_data.graph.node[1].input[0] = "missing"
        self.save(graph_data, check=False)
        for file, code in [(self.baseline, 0), (self.model, 1)]:
            upstream = self.root / f"ref-{code}.json"
            local = self.root / f"ours-{code}.json"
            oracle = polygraphy("check", "lint", file, "-o", upstream)
            self.assertEqual(oracle.returncode, code, oracle.stderr)
            ref = json.loads(upstream.read_text())
            actual = self.report(
                "check", "lint", file, "--threads", "1", "--output", local, status=code
            )
            self.assertEqual(actual, json.loads(local.read_text()))
            self.assertEqual(set(actual["summary"]["passing"]), set(ref["summary"]["passing"]))
            if code:
                self.assertEqual(actual["summary"]["failing"], ["add"])
                self.assertEqual(actual["summary"]["skipped"], ["sum"])
                self.assertIn("missing", actual["lint_entries"][0]["message"])

    def test_runtime_stage_catches_invalid_operator(self):
        example = onnx.load(self.baseline)
        example.graph.node[0].op_type = "NoSuchOperator"
        self.save(example, check=False)
        args = ["check", "lint", self.model]
        self.assertTrue(self.report(*args, "--static")["passed"])
        runtime = self.report(*args, "--threads", "1", status=1)
        self.assertEqual(runtime["lint_entries"][-1]["source"], "onnxruntime")
        self.assertIn("NoSuchOperator", runtime["lint_entries"][-1]["message"])

    def test_malformed_models_and_output_safety(self):
        self.model.write_bytes(b"\x3a\x82")
        args = ["check", "lint", self.model, "--static"]
        self.assertEqual(
            self.report(*args, status=1)["lint_entries"][0]["source"], "onnx_loader"
        )
        self.call(*args, "--threads", "2", status=2)
        self.call(*args, "-o", self.model, status=2)
        self.assertEqual(self.model.read_bytes(), b"\x3a\x82")
        self.call("inspect", "model", self.model, "--graph", status=2)
        example = onnx.load(self.baseline)
        example.graph.node[1].output[0] = "positive"
        example.graph.initializer[0].raw_data = b"\x01"
        del example.opset_import[:]
        self.save(example, check=False)
        errors = self.report(*args, status=1)["lint_entries"]
        for text in ["opset", "initializer", "multiple producers", "no producer"]:
            self.assertTrue(any(text in e["message"] for e in errors), errors)

    def test_runtime_probe_and_configuration_errors(self):
        import onnxruntime as ort

        probe = self.report("inspect", "runtime")
        self.assertEqual(
            probe, dict(version=ort.__version__, providers=ort.get_available_providers())
        )
        with patch.dict(os.environ, MTC_ONNXRUNTIME_LIBRARY=str(self.root / "absent")):
            self.call("inspect", "runtime", status=2)
            self.call("check", "lint", self.baseline, status=2)
            self.assertTrue(self.report("check", "lint", self.baseline, "--static")["passed"])
        self.call(
            "check", "lint", self.baseline, "--threads", "1", "--shape", "x", "1,3", status=2
        )
        if "CUDAExecutionProvider" not in probe["providers"]:
            self.call(
                "check", "lint", self.baseline, "--threads", "1", "--provider", "cuda", status=2
            )

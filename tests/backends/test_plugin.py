# SPDX-License-Identifier: Apache-2.0

"""Round-trip Polygraphy configs and compare edited outputs with the original."""

import json
import shutil
from unittest.mock import patch

import numpy as np
import onnx
import yaml
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port

from cli_support import EXAMPLES
from examples.plugins.generate import activations

RULES = EXAMPLES / "plugins/rules"
HOOKS = EXAMPLES / "plugins/hooks"


class PluginTools(GraphCase):
    def setUp(self):
        super().setUp()
        self.save(activations())
        self.file = self.root / "config.yaml"
        self.rules = self.root / "rules"
        shutil.copytree(RULES, self.rules)
        self.pattern = self.rules / "Leaky/pattern.json"

    def upstream(self, *args):
        result = polygraphy("plugin", *args)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

    def edited(self, *paths):
        x = {"x": np.random.RandomState(13).normal(size=(19, 32)).astype("f")}
        expected = execute(self.model, x)
        for path in paths:
            m = onnx.load(path)
            onnx.checker.check_model(m, full_check=True)
            self.assertEqual([n.op_type for n in m.graph.node], ["LeakyRelu", "LeakyRelu"])
            self.assertEqual([p.name for p in m.graph.output], ["h", "y"])
            for reference, actual in zip(expected, execute(path, x), strict=True):
                np.testing.assert_array_equal(actual, reference)

    def test_match_and_replace_cross_tool_yaml(self):
        args = (self.model, "--plugin-dir", HOOKS)
        upstream = self.root / "poly.yaml"
        self.upstream("match", *args, "-o", upstream)
        self.call("plugin", "match", self.model, "--plugin-dir", RULES)
        native = yaml.safe_load(self.file.read_text())
        self.assertEqual(native, yaml.safe_load(upstream.read_text()))
        self.assertEqual([i["attributes"]["alpha"] for i in native["instances"]], [0.25, 0.125])
        hooks = self.root / "hooks.yaml"
        self.call("plugin", "match", *args, "--allow-python", "-o", hooks)
        self.assertEqual(native, yaml.safe_load(hooks.read_text()))
        oracle = self.root / "poly.onnx"
        self.upstream("replace", *args, "--config", self.file, "-o", oracle)
        report = self.report(
            "plugin", "replace", self.model, "--config", upstream, "--verify", "-o", self.output
        )
        self.assertEqual(report["matches"], {"Leaky": 2})
        self.edited(oracle, self.output)

    def test_native_rules_json_filters_and_exclusive_outputs(self):
        args = (self.model, "--plugin-dir", self.rules)
        with patch.dict("os.environ", {"MTC_PYTHON": str(self.root / "missing-python")}):
            listing = self.report("plugin", "list", *args, "--include", "Leaky")
            self.assertEqual(listing, {"matches": {"Leaky": 2}, "output": None})
            self.assertFalse(self.file.exists())
            self.assertEqual(
                self.report("plugin", "list", *args, "--exclude", "Leaky")["matches"], {}
            )
            config = self.root / "config.json"
            self.call("plugin", "match", *args, "-o", config)
            before = config.read_bytes()
            self.call("plugin", "match", *args, "-o", config, status=2)
            self.assertEqual(config.read_bytes(), before)
            self.call("plugin", "replace", self.model, "--config", config)
            self.edited(self.root / "replaced.onnx")
            for options in [
                ["--include", "none"],
                ["--include", "--exclude"],
                ["--include", "Leaky", "--exclude", "Other"],
            ]:
                self.call("plugin", "list", *args, *options, status=2)

    def test_custom_python_replacement_needs_an_explicit_request(self):
        root = self.root / "hooks"
        shutil.copytree(HOOKS, root)
        plugin = root / "Leaky/pattern.py"
        with plugin.open("a") as out:
            out.write("""
def replace_with_plugin(graph,input_tensors,output_tensors,attrs,op):
    output_tensors[0].inputs.clear()
    graph.layer(name="hook_" + output_tensors[0].name, op=op, inputs=input_tensors,
                outputs=output_tensors, attrs=attrs)
    return True
""")
        args = (self.model, "--plugin-dir", root)
        self.assertIn("--allow-python", self.call("plugin", "list", *args, status=2))
        self.call("plugin", "match", *args, "--allow-python")
        self.call("plugin", "replace", *args, "--allow-python", "-o", self.output)
        self.edited(self.output)
        self.assertEqual(
            [n.name for n in onnx.load(self.output).graph.node], ["hook_h", "hook_y"]
        )

    def test_shared_intermediate_is_not_a_closed_match(self):
        m = activations()
        m.graph.output.append(port("copy_0", FP, ["batch", 32]))
        self.save(m)
        report = self.report("plugin", "match", self.model, "--plugin-dir", RULES)
        self.assertEqual(report["matches"], {"Leaky": 1})
        doc = yaml.safe_load(self.file.read_text())
        self.assertEqual(doc["instances"][0]["inputs"], ["h"])
        doc["instances"] = [{"inputs": ["x"], "outputs": ["h"]}]
        self.file.write_text(json.dumps(doc))
        error = self.call("plugin", "replace", self.model, "-o", self.output, status=2)
        self.assertIn("shared", error)
        self.assertFalse(self.output.exists())

    def test_subgraph_capture_keeps_an_intermediate_live(self):
        m = activations()
        shape = ["batch", 32]
        m.graph.input.append(port("flag", onnx.TensorProto.BOOL, []))
        m.graph.output.append(port("observed", FP, shape))

        def branch(name, source):
            return onnx.helper.make_graph(
                [node("Identity", [source], [name])], name, [], [port(name, FP, shape)]
            )

        m.graph.node.append(
            node(
                "If",
                ["flag"],
                ["observed"],
                then_branch=branch("a", "copy_0"),
                else_branch=branch("b", "x"),
            )
        )
        self.save(m)
        matches = self.report("plugin", "match", self.model, "--plugin-dir", RULES)
        self.assertEqual(matches["matches"], {"Leaky": 1})
        self.call("plugin", "replace", self.model, "--verify", "-o", self.output)
        for flag in [False, True]:
            feed = {"x": np.full((2, 32), -2.0, "f"), "flag": np.array(flag)}
            for x, y in zip(execute(self.model, feed), execute(self.output, feed), strict=True):
                np.testing.assert_array_equal(x, y)

    def test_branched_pattern_with_reused_input_and_constant(self):
        nodes = [
            node("Mul", ["x", "x"], ["square"]),
            node("Mul", ["x", "weight"], ["scaled"]),
            node("Add", ["square", "scaled"], ["y"]),
        ]
        weight = onnx.helper.make_tensor("weight", FP, [], [2.0])
        self.save(graph(nodes, [port("x", FP, [2])], [port("y", FP, [2])], [weight]))
        rule = {
            "name": "Leaky",
            "op": "Quadratic",
            "domain": "test.ops",
            "opset": 2,
            "inputs": ["a", "c"],
            "constants": ["c"],
            "outputs": ["out"],
            "nodes": [
                {"op": "Mul", "inputs": ["a", "a"], "outputs": ["b"]},
                {"op": "Mul", "inputs": ["a", "c"], "outputs": ["d"]},
                {"op": "Add", "inputs": ["b", "d"], "outputs": ["out"]},
            ],
        }
        self.pattern.write_text(json.dumps(rule))
        args = (self.model, "--plugin-dir", self.rules)
        self.assertEqual(self.report("plugin", "match", *args)["matches"], {"Leaky": 1})
        self.call("plugin", "replace", *args, "-o", self.output)
        model = onnx.load(self.output)
        self.assertEqual(len(model.graph.node), 1)
        self.assertEqual(model.graph.node[0].domain, "test.ops")
        self.assertEqual(list(model.graph.node[0].input), ["x", "weight"])
        self.assertEqual(model.opset_import[-1].version, 2)
        self.call("plugin", "replace", *args, "--verify", status=2)
        self.assertFalse((self.root / "replaced.onnx").exists())
        rule["constants"] = ["a"]
        self.pattern.write_text(json.dumps(rule))
        self.assertEqual(self.report("plugin", "list", *args)["matches"], {"Leaky": 0})

    def test_unsafe_duplicate_or_stale_config_is_rejected(self):
        base = {"name": "Leaky", "op": "Identity"}
        for instances in (
            [{"inputs": ["x"], "outputs": ["missing"]}],
            [{"inputs": ["x", "other"], "outputs": ["y"]}],
            [{"inputs": [], "outputs": ["y"]}],
            [{"inputs": ["x"], "outputs": ["h"]}, {"inputs": ["x"], "outputs": ["y"]}],
        ):
            self.file.write_text(json.dumps({**base, "instances": instances}))
            self.call("plugin", "replace", self.model, "-o", self.output, status=2)
        for bad in (
            "!!python/object/apply:builtins.print ['disallowed']",
            "name: Leaky\nname: bad\nop: Identity\ninstances: []",
            '{"name":"../bad","op":"Identity","instances":[]}',
        ):
            self.file.write_text(bad)
            self.call("plugin", "replace", self.model, "-o", self.output, status=2)
        self.assertFalse(self.output.exists())


class TunePlugins(GraphCase):
    def setUp(self):
        super().setUp()
        self.save(activations())
        self.config = self.root / "matched.yaml"
        self.report_path = self.root / "trials.json"
        self.match = ["plugin", "autotune", self.model, "--plugin-dir", RULES]
        self.tune = [
            "plugin",
            "autotune",
            self.model,
            "--onnxrt",
            "--load-config-yaml",
            self.config,
            "--iterations",
            "3",
            "--dim",
            "batch",
            "5",
            "--range",
            "-3",
            "2",
            "--atol",
            "0",
            "--rtol",
            "0",
            "--repeats",
            "5",
            "--report",
            self.report_path,
            "-o",
            self.output,
        ]

    def test_skip_then_search_and_verify_without_an_sdk(self):
        with patch.dict("os.environ", {"MTC_TRT_BRIDGE": str(self.root / "no-trt")}):
            result = self.report(
                *self.match, "--skip-autotuning", "--save-config-yaml", self.config
            )
            self.assertTrue(result["skipped"])
            self.assertEqual(result["matches"], {"Leaky": 2})
            chosen = self.report(*self.tune)
        self.assertEqual(chosen, json.loads(self.report_path.read_text()))
        self.assertEqual(chosen["num_combinations_tested"], 3)
        self.assertEqual(chosen["trials"][0]["outputs"], [[["h"]]])
        self.assertEqual(chosen["trials"][1]["outputs"][0][-1], ["y"])
        self.assertEqual(chosen["samples"], 3)
        self.assertTrue(chosen["trials"][0]["passed"])
        latency = min(trial["latency_ms"] for trial in chosen["trials"])
        self.assertEqual(chosen["best_ms"], min(chosen["baseline_ms"], latency))
        count = sum(len(item["instances"]) for item in chosen["selected_config"])
        self.assertEqual(len(onnx.load(self.output).graph.node), 4 - count)
        self.config.write_text(json.dumps(chosen["selected_config"]))
        replay = self.root / "replay.onnx"
        self.call("plugin", "replace", self.model, "--config", self.config, "-o", replay)
        self.assertEqual(replay.read_bytes(), self.output.read_bytes())
        pair = self.report(
            "run", self.model, self.output, "--dim", "batch", "23", "--atol", "0", "--rtol", "0"
        )
        self.assertTrue(pair["passed"])

    def test_invalid_replacement_and_numerically_incorrect_plugin_never_win(self):
        docs = []
        for name, op, source, target in [
            ("wrong", "Relu", "x", "h"),
            ("broken", "NoSuchOp", "h", "y"),
        ]:
            docs.append(
                {
                    "name": name,
                    "op": op,
                    "instances": [{"inputs": [source], "outputs": [target]}],
                }
            )
        self.config.write_text(yaml.safe_dump_all(docs))
        chosen = self.report(*self.tune, "--autotune-mode", "exhaustive", "--threshold", "0")
        self.assertEqual(chosen["num_combinations_tested"], 4)
        self.assertEqual(chosen["selected"], [])
        self.assertTrue(all(not record["passed"] for record in chosen["trials"]))
        self.assertIn("output mismatch", chosen["trials"][0]["error"])
        self.assertIn("NoSuchOp", chosen["trials"][1]["error"])
        self.assertEqual(chosen["performance_improvement"], 0)
        self.assertEqual(self.model.read_bytes(), self.output.read_bytes())

    def test_budget_input_replay_and_rollback(self):
        self.call(*self.match, "--skip-autotuning", "--save-config-yaml", self.config)
        inputs = self.root / "inputs.npz"
        np.savez(inputs, x=np.zeros((6, 32), dtype="f"))
        result = self.report(
            *self.match,
            "--onnxrt",
            "--load-inputs",
            inputs,
            "--max-combinations",
            "1",
            "--warm-up",
            "0",
            "--repeats",
            "2",
            "-o",
            self.output,
        )
        self.assertEqual(result["num_combinations_tested"], 1)
        self.assertEqual(result["trials"], [])
        self.assertEqual(self.model.read_bytes(), self.output.read_bytes())
        self.output.unlink()
        self.call(
            *self.tune, "--save-config-yaml", self.root / "missing" / "config.yaml", status=2
        )
        self.assertFalse(self.output.exists())
        self.assertFalse(self.report_path.exists())
        self.report_path.write_text("original")
        self.call(*self.tune, status=2)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.report_path.read_text(), "original")

    def test_bad_options(self):
        for flags in [
            ["--max-combinations", "0"],
            ["--autotune-mode", "random"],
            ["--repeats", "0"],
            ["--threshold", "2"],
            ["--atol", "NaN"],
            ["--timing-cache", "a.cache", "--no-timing-cache"],
            ["--fp16", "--onnxrt"],
            ["--load-inputs", "a.json", "--seed", "4"],
            ["--skip-autotuning", "-o", self.output],
            ["--verify"],
            ["--report", self.output, "-o", self.output],
        ]:
            self.call(*self.match, *flags, status=2)
        self.assertFalse(self.output.exists())

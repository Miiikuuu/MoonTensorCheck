# SPDX-License-Identifier: Apache-2.0
"""Read physical board metadata independently of an AscendCL runtime."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli_support import CLI, EXAMPLES, invoke

SCRIPT = EXAMPLES / "ascend" / "verify_mnist.py"


class Board(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        tool = self.root / "test npu-smi"
        tool.write_text(
            "#!/usr/bin/env python3\n"
            "import json,os,sys\n"
            "with open(os.environ['SMI_LOG'], 'a') as stream:\n"
            "    print(json.dumps(sys.argv[1:]),file=stream)\n"
            "print('NPU ID : 7')\n"
            "if sys.argv[3]=='board':\n"
            "    print('Serial Number : private-board-id')\n"
            "    print('Chip Name : '+os.environ['SMI_CHIP'])\n"
            "    print('NPU Name : '+os.environ['SMI_NAME'])\n"
            "else:\n"
            "    print('Health Status : '+os.environ['SMI_HEALTH'])\n"
            "    if os.environ['SMI_HEALTH']=='Critical': print('Error Code : 8F19800C')\n"
            "sys.exit(int(os.environ.get('SMI_EXIT','0')))\n",
            encoding="utf8",
        )
        tool.chmod(0o700)
        atc = self.root / "test atc"
        atc.write_text(
            "#!/usr/bin/env python3\n"
            "import json,os,pathlib,sys\n"
            "if sys.argv[1]=='--mode=6':\n"
            "    assert len(sys.argv)==3 and sys.argv[2].startswith('--om=')\n"
            "    args=json.loads(pathlib.Path(sys.argv[2][5:]).read_bytes())\n"
            "    soc=next(x.split('=')[1] for x in args if x.startswith('--soc_version='))\n"
            "    soc=os.getenv('STUB_OM_SOC',soc)\n"
            "    print('Original Atc command line: --model=/private-path --soc_version=other')\n"
            "    print(f'system   info: atc_version[9.2.1], soc_version[{soc}], framework_type[Onnx].')\n"
            "else:\n"
            "    pathlib.Path('model.om').write_text(json.dumps(sys.argv[1:]))\n",
            encoding="utf8",
        )
        atc.chmod(0o700)
        self.log = self.root / "calls"
        self.enterContext(
            patch.dict(
                os.environ,
                MTC_NPU_SMI=str(tool),
                MTC_ATC=str(atc),
                MTC_ASCENDCL_LIBRARY="/missing/ascend.so",
                MTC_ONNXRUNTIME_LIBRARY="/missing/ort.so",
                SMI_LOG=str(self.log),
                SMI_CHIP="Ascend950PR",
                SMI_NAME="9579",
                SMI_HEALTH="OK",
                SMI_EXIT="0",
            )
        )
        self.board = ["inspect", "board", "--ascend", "--npu-id", "7", "--json"]
        self.om = self.root / "demo.om"
        self.convert = ["convert", EXAMPLES / "ascend/changed.onnx", "-o", self.om]

    def test_a3_keeps_physical_chip_selection_separate_from_logical_device(self):
        with patch.dict(os.environ, SMI_CHIP="Ascend910", SMI_NAME="9381"):
            proc = invoke(*self.board, "--chip-id", "1", "--require-healthy")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        info = json.loads(proc.stdout)
        self.assertEqual((info["soc"], info["chip_id"]), ("Ascend910_9381", 1))
        self.assertTrue(info["healthy"])
        self.assertNotIn("private-board-id", proc.stdout + proc.stderr)
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(
            calls,
            [["info", "-t", kind, "-i", "7", "-c", "1"] for kind in ("board", "health")],
        )

    def test_critical_health_is_observable_and_can_fail_a_job_before_activation(self):
        with patch.dict(os.environ, SMI_HEALTH="Critical"):
            query = invoke(*self.board)
            check = invoke(*self.board, "--require-healthy")
        self.assertEqual(query.returncode, 0, query.stderr)
        self.assertEqual(check.returncode, 2, check.stderr)
        self.assertEqual(check.stdout, query.stdout)
        info = json.loads(query.stdout)
        self.assertEqual(info["soc"], "Ascend950PR_9579")
        self.assertFalse(info["healthy"])
        self.assertEqual(info["error_code"], "8F19800C")
        self.assertIn("Critical", check.stderr)
        self.assertNotIn("AscendCL", check.stderr)

    def test_offline_atc_can_use_target_metadata_without_a_healthy_device(self):
        with patch.dict(
            os.environ, SMI_CHIP="Ascend950DT", SMI_NAME="9581", SMI_HEALTH="Critical"
        ):
            result = invoke(*self.convert, "--npu-id", "7", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["soc_version"], "Ascend950DT_9581")
        self.assertIn("--soc_version=Ascend950DT_9581", json.loads(self.om.read_bytes()))

    def test_invalid_selectors_never_run_external_programs(self):
        for flags in [
            [*self.board, "--device", "0"],
            [*self.board, "--chip-id", "-1"],
            [*self.board, "--npu-id", "7"],
            ["inspect", "board", "--ascend", "--chip-id", "0"],
            [*self.convert, "--soc-version", "Ascend910B4", "--chip-id", "0"],
            [*self.convert, "--soc-version", "Ascend910B4", "--npu-id", "7"],
            [*self.convert, "--npu-id", "-1"],
        ]:
            with self.subTest(flags=flags):
                self.assertEqual(invoke(*flags).returncode, 2)
        self.assertFalse(self.log.exists())
        self.assertFalse(self.om.exists())

    def test_inspect_om_reports_its_own_target_and_rejects_a_cross_board_mixup(self):
        path = self.root / "two words;literal.om"
        path.write_text('["--soc_version=Ascend950DT_9581"]', encoding="utf8")
        args = ["inspect", "model", path, "--atc", "--json"]
        expected = {
            "soc_version": "Ascend950DT_9581",
            "atc_version": "9.2.1",
            "framework_type": "Onnx",
        }
        for extra in ([], ["--soc-version", "Ascend950DT_9581"]):
            info = invoke(*args, *extra)
            self.assertEqual(info.returncode, 0, info.stderr)
            self.assertEqual(json.loads(info.stdout), expected)
            self.assertNotIn("private-path", info.stdout + info.stderr)
        self.assertFalse(self.log.exists())
        mismatch = invoke(*args, "--npu-id", "7")
        self.assertEqual(mismatch.returncode, 2)
        self.assertEqual(json.loads(mismatch.stdout), expected)
        self.assertIn("Ascend950PR_9579", mismatch.stderr)
        self.assertNotIn("private-path", mismatch.stderr)
        for extra in (
            ["--device", "0"],
            ["--soc-version", "A", "--npu-id", "7"],
            ["--chip-id", "0"],
        ):
            self.assertEqual(invoke(*args, *extra).returncode, 2)

    def test_wrong_om_target_prevents_a_compilation_report(self):
        model = self.root / "mnist.onnx"
        model.write_bytes(b"test graph")
        with patch.dict(os.environ, STUB_OM_SOC="Ascend910_9381"):
            info = self.verify("--compile-only", model, "--soc-version", "Ascend950DT_9581")
        self.assertEqual(info.returncode, 2, info.stderr)
        self.assertIn("Ascend910_9381", info.stderr)
        self.assertFalse((self.root / "report/compilation.json").exists())
        self.assertFalse(self.log.exists())

    def test_failure_cannot_be_mistaken_for_a_valid_soc(self):
        for settings in [
            {"SMI_CHIP": "Unknown"},
            {"SMI_NAME": "9579;invalid"},
            {"SMI_NAME": ""},
            {"SMI_EXIT": "9"},
            {"MTC_NPU_SMI": "/missing/npu-smi"},
        ]:
            with self.subTest(settings=settings), patch.dict(os.environ, **settings):
                result = invoke(*self.convert, "--npu-id", "7")
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("private-board-id", result.stderr)
                self.assertFalse(self.om.exists())

    def verify(self, *flags, out="report"):
        return subprocess.run(
            [sys.executable, SCRIPT, "--cli", CLI, "--out", self.root / out, *flags],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    def smoke(self, *target, out="smoke"):
        return subprocess.run(
            ["bash", SCRIPT.with_name("smoke.sh"), CLI, *target, self.root / out, "0"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )

    def test_dynamic_smoke_rejects_a_fault_before_opening_the_runtime(self):
        with patch.dict(os.environ, SMI_HEALTH="Critical"):
            proc = self.smoke("--npu-id", "7")
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("Critical", proc.stderr)
        self.assertFalse((self.root / "smoke/runtime.json").exists())
        self.assertFalse((self.root / "smoke/demo.om").exists())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux AscendCL loader")
    def test_dynamic_smoke_rechecks_health_and_the_om_target(self):
        from test_ascend import fake_runtime

        with patch.dict(
            os.environ,
            MTC_ASCENDCL_LIBRARY=str(fake_runtime(self.root)),
            MTC_FAKE_ACL_CASE="batch",
            SMI_CHIP="Ascend910",
            SMI_NAME="9381",
        ):
            selected = self.smoke("--npu-id", "7", "--chip-id", "1")
            self.assertEqual(selected.returncode, 0, selected.stderr)
            logs = [json.loads(x) for x in self.log.read_text().splitlines()]
            self.assertTrue(all(row[-2:] == ["-c", "1"] for row in logs))
            with patch.dict(os.environ, STUB_OM_SOC="Ascend950PR_9579"):
                bad = self.smoke("--npu-id", "7", out="mismatch")
            self.assertEqual(bad.returncode, 2, bad.stderr)
            self.assertFalse((self.root / "mismatch/model.json").exists())
            manual = self.smoke("Ascend910B4", out="manual")
            self.assertEqual(manual.returncode, 0, manual.stderr)
        for directory, soc in [("smoke", "Ascend910_9381"), ("manual", "Ascend910B4")]:
            dest = self.root / directory
            info = json.loads((dest / "compilation.json").read_bytes())
            self.assertEqual(info["soc_version"], soc)
            report = json.loads((dest / "report.json").read_bytes())
            self.assertEqual(report["pairs"][0]["matched"], 5)

    def test_offline_mnist_compile_records_all_targets_without_loading_models(self):
        model = self.root / "mnist-12.onnx"
        model.write_bytes(b"test graph")
        proc = self.verify(
            "--compile-only", model, "--soc-version", "Ascend910_9381", "--with-bf16"
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["stage"], "compilation")
        self.assertNotIn("passed", report)
        self.assertFalse(self.log.exists())
        self.assertEqual(list(report["models"]), ["origin", "fp16", "mixed_bfloat16"])
        for mode, item in report["models"].items():
            self.assertEqual(item["metadata"]["soc_version"], report["soc_version"])
            contents = (self.root / "report" / item["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(contents).hexdigest(), item["sha256"])
            self.assertEqual(len(contents), item["bytes"])
            self.assertIn("--precision_mode_v2=" + mode, json.loads(contents))
        with patch.dict(os.environ, SMI_HEALTH="Critical"):
            by_id = self.verify("--compile-only", model, "--npu-id", "7", out="by-id")
        self.assertEqual(by_id.returncode, 0, by_id.stderr)
        self.assertEqual(json.loads(by_id.stdout)["soc_version"], "Ascend950PR_9579")
        self.assertFalse((self.root / "by-id/outputs.json").exists())

    def test_live_mnist_fails_before_runtime_loading_on_unhealthy_boards(self):
        with patch.dict(os.environ, SMI_HEALTH="Critical"):
            proc = self.verify("--run-dir", self.root, "--npu-id", "7", "--device", "0")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("Critical", proc.stderr)
        self.assertNotIn("could not load", proc.stderr)
        self.assertFalse(json.loads((self.root / "report/board.json").read_bytes())["healthy"])
        self.assertFalse((self.root / "report/ascend.json").exists())

    def test_optional_bf16_recording_compares_each_runner_to_cpu(self):
        # A synthetic fourth runner checks protocol support, not device precision.
        sample = json.loads((SCRIPT.parent / "mnist-910b4.json").read_bytes())
        extra = dict(sample["runners"][0], name="ascend-mixed-bfloat16")
        sample["runners"].append(extra)
        source = self.root / "sample.json"
        source.write_text(json.dumps(sample), encoding="utf8")
        proc = self.verify("--replay", source)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        result = json.loads(proc.stdout)
        self.assertEqual([x["mismatches"] for x in result["results"].values()], [97, 107, 0])
        self.assertFalse(self.log.exists())
        oracle = subprocess.run(
            [
                sys.executable,
                SCRIPT.with_name("check_polygraphy.py"),
                source,
                self.root / "report",
            ],
            capture_output=True,
            check=True,
            timeout=25,
        )
        self.assertEqual(json.loads(oracle.stdout), result["results"])

    def test_inconsistent_modes_are_rejected_before_probing_an_npu(self):
        for flags in [
            ["--replay", "missing", "--npu-id", "7"],
            ["--compile-only", "model.onnx"],
            ["--compile-only", "model.onnx", "--soc-version", "Ascend910B4", "--npu-id", "7"],
            ["--run-dir", "missing", "--chip-id", "0"],
            ["--compile-only", "model.onnx", "--npu-id", "7", "--device", "0"],
        ]:
            with self.subTest(flags=flags):
                self.assertEqual(self.verify(*flags).returncode, 2)
        self.assertFalse(self.log.exists())
        self.assertFalse((self.root / "report").exists())

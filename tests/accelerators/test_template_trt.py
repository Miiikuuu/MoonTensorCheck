# SPDX-License-Identifier: Apache-2.0

"""Use the generated network and builder both directly and from Polygraphy."""

import sys

from trt_support import BOUNDS, EXACT, EngineTest, call, invoke, report, upstream


class TemplateLoaders(EngineTest):
    def test_config_and_network_loaders(self):
        network = self.root / "network.py"
        config = self.root / "config.py"
        call("template", "trt-network", self.model, "-o", network)
        call("template", "trt-network", "-o", self.root / "empty.py", "--strongly-typed")
        call(
            "template",
            "trt-config",
            *BOUNDS,
            "--fp16",
            "--memory-pool-limit",
            "workspace:128M",
            "--layer-precisions",
            "relu:float32",
            "--precision-constraints",
            "obey",
            "-o",
            config,
        )
        program = """import empty,network,config,tensorrt as trt
builder,blank=empty.load_network()
assert blank.num_layers==0
builder,model,parser=network.load_network()
cfg=config.load_config(builder,model)
assert cfg.num_optimization_profiles==1
assert cfg.get_flag(trt.BuilderFlag.FP16)
assert cfg.get_memory_pool_limit(trt.MemoryPoolType.WORKSPACE)==128*1024**2
assert next(layer for layer in model if layer.name=="relu").precision==trt.float32
plan=builder.build_serialized_network(model,cfg)
assert plan
with open("direct.engine","xb") as output:
    output.write(plan)
"""
        invoke(sys.executable, "-c", program, directory=self.root)
        oracle = self.root / "oracle.engine"
        upstream(
            "convert",
            network,
            "--model-type",
            "trt-network-script",
            "--trt-config-script",
            config,
            "--convert-to",
            "trt",
            "-o",
            oracle,
        )
        result = report(
            "run",
            self.root / "direct.engine",
            oracle,
            "--input-shapes",
            "x:[16,2]",
            "--iterations",
            "4",
            *EXACT,
        )
        self.assert_exact(result, 4)

    def test_use_timing_cache_and_reject_missing_layers(self):
        call("template", "trt-network", self.model, "-o", self.root / "network.py")
        call(
            "template",
            "trt-config",
            *BOUNDS,
            "--load-timing-cache",
            self.cache,
            "-o",
            self.root / "cached.py",
        )
        call(
            "template",
            "trt-config",
            *BOUNDS,
            "--layer-precisions",
            "missing:float32",
            "--precision-constraints",
            "obey",
            "-o",
            self.root / "invalid.py",
        )
        program = """import cached,invalid,network
builder,model,parser=network.load_network()
cfg=cached.load_config(builder,model)
assert cfg.get_timing_cache() is not None
assert builder.build_serialized_network(model,cfg)
try:
    invalid.load_config(builder,model)
except ValueError as error:
    assert 'missing' in str(error)
else:
    raise AssertionError("unknown layer accepted")
"""
        invoke(sys.executable, "-c", program, directory=self.root)

    def test_entropy_cache_build_matches_native_int8(self):
        from test_calibration import FORCE, GENERATE, PROFILE

        from cli_support import EXAMPLES

        model = self.root / "calibration.onnx"
        cache = self.root / "int8.cache"
        engine = self.root / "int8.engine"
        invoke(sys.executable, EXAMPLES / "trt/calibration.py", model)
        flags = ["--int8", *PROFILE, *FORCE, "--calibration-cache", cache]
        call("convert", model, *flags, *GENERATE, "-o", engine)
        before = cache.read_bytes()
        call("template", "trt-network", model, "-o", self.root / "network.py")
        call("template", "trt-config", *flags, "-o", self.root / "config.py")
        program = """import config,network
builder,model,parser=network.load_network()
cfg=config.load_config(builder,model)
assert cfg.int8_calibrator is not None
plan=builder.build_serialized_network(model,cfg)
assert plan
with open("template.engine","xb") as output:
    output.write(plan)
"""
        invoke(sys.executable, "-c", program, directory=self.root)
        self.assertEqual(cache.read_bytes(), before)
        self.assert_exact(
            report(
                "run",
                engine,
                self.root / "template.engine",
                "--input-shapes",
                "x:[7,64]",
                "--iterations",
                "3",
                *EXACT,
            ),
            3,
        )

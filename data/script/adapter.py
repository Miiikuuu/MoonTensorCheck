# SPDX-License-Identifier: Apache-2.0
"""Read one feed per request from an explicitly selected Python factory."""

import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path


class ScriptLoader:
    info = {"inputs": []}

    def __init__(self, config):
        path = Path(config["path"]).resolve(strict=True)
        name = config["function"]
        if not path.is_file() or path.suffix != ".py" or not name.isidentifier():
            raise ValueError("expected a Python file and a loader function name")
        spec = importlib.util.spec_from_file_location("mtc_input_loader", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load input script {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        # Keep imports from siblings available during lazy iteration.
        sys.path.insert(0, str(path.parent))
        spec.loader.exec_module(module)
        factory = getattr(module, name, None)
        if not callable(factory):
            raise TypeError(f"{path}: expected a callable named {name}")
        samples = factory()
        if isinstance(samples, Mapping):
            raise TypeError(
                "return an iterable of input mappings, such as a list of dictionaries"
            )
        self.samples = iter(samples)
        self.index = 0

    def next_feed(self):
        try:
            feed = next(self.samples)
        except StopIteration:
            return None
        if not isinstance(feed, Mapping):
            raise TypeError(f"sample {self.index}: expected an input mapping")
        if any(not isinstance(key, str) or not key.strip() for key in feed):
            raise ValueError(f"sample {self.index}: input names must be nonempty strings")
        self.index += 1
        return feed

    def close(self):
        close = getattr(self.samples, "close", None)
        if close is not None:
            close()


def create_session(config):
    return ScriptLoader(config)

# SPDX-License-Identifier: Apache-2.0
"""Resolve explicitly requested callbacks once per script worker."""

import importlib.util
import sys
from pathlib import Path


def bind_script(factory):
    def create_session(config):
        modules = {}
        return factory(config, lambda spec: load_function(spec, modules))

    return create_session


def load_function(specification, modules):
    path = Path(specification["path"]).resolve(strict=True)
    name = specification["function"]
    if not path.is_file() or path.suffix != ".py" or not name.isidentifier():
        raise ValueError("expected a Python file and a function name")
    if path not in modules:
        spec = importlib.util.spec_from_file_location(f"mtc_script_{len(modules)}", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load script {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        # Keep imports from siblings available during lazy iteration.
        sys.path.insert(0, str(path.parent))
        # Always run the selected source. A cached .pyc can match the size
        # and timestamp after a threshold edit in the same second.
        code = compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
        exec(code, module.__dict__)
        modules[path] = module
    callback = getattr(modules[path], name, None)
    if not callable(callback):
        raise TypeError(f"{path}: expected a callable named {name}")
    return callback

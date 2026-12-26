# SPDX-License-Identifier: Apache-2.0
"""Apply explicitly selected callbacks to named runner outputs."""

import sys
from collections import OrderedDict


class IterationResult(OrderedDict):
    """Output mapping with the public iteration metadata used by callbacks."""

    def __init__(self, outputs=None, runtime=None, runner_name=None):
        super().__init__(outputs or {})
        self.runtime = runtime
        self.runner_name = runner_name


def named_values(result, kind):
    # Polygraphy's IterationResult also provides items() without inheriting
    # from collections.abc.Mapping.
    if not callable(getattr(result, "items", None)):
        raise TypeError(f"expected a nonempty mapping of {kind}")
    values = {}
    for key, value in result.items():
        if not isinstance(key, str) or not key.strip() or key in values:
            raise ValueError(f"expected unique, nonblank string names for {kind}")
        values[key] = value
    if not values:
        raise ValueError(f"expected a nonempty mapping of {kind}")
    return values


def output_callback(load, spec):
    callback = load(spec)
    if isinstance(callback, type):
        callback = callback()
        if not callable(callback):
            raise TypeError(f"{spec['function']}: expected a callable instance")
    return callback


class OutputScripts:
    info = {"inputs": []}

    def __init__(self, config, load):
        if config["postprocess"]:
            self.transform = output_callback(load, config["postprocess"])
        if config["compare"]:
            self.evaluate = output_callback(load, config["compare"])
        # A script can explicitly import the upstream type for type checks
        # or additional methods. Plain NumPy scripts need no Polygraphy.
        self.result_type = getattr(
            sys.modules.get("polygraphy.comparator"), "IterationResult", IterationResult
        )

    def iteration(self, outputs, runner_name, runtime):
        return self.result_type(outputs=outputs, runner_name=runner_name, runtime=runtime)

    def postprocess(self, row):
        return named_values(self.transform(row), "outputs")

    def compare(self, left, right):
        import numpy as np

        results = named_values(self.evaluate(left, right), "comparison verdicts")
        for name, passed in results.items():
            if not isinstance(passed, (bool, np.bool_)):
                raise TypeError(f"{name}: expected a boolean comparison verdict")
            results[name] = bool(passed)
        return results

    def close(self):
        pass


def create_script(config, load):
    return OutputScripts(config, load)

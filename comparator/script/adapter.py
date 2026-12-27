# SPDX-License-Identifier: Apache-2.0
"""Apply explicitly selected callbacks to named runner outputs."""

import math
import numbers
import sys
from collections import OrderedDict

_THRESHOLDS = {
    "OutputCompareResult": "SimpleThreshold",
    "L2Result": "L2Threshold",
    "CosineSimilarityResult": "CosineSimilarityThreshold",
    "PsnrResult": "PsnrThreshold",
    "SnrResult": "SnrThreshold",
    "PerceptualMetricsResult": "LpipsThreshold",
}


def polygraphy_type(value, allowed):
    # Only look at classes the user's script has already imported. A mapping
    # with the right tag, or an object implementing __bool__, is not a score.
    module = sys.modules.get("polygraphy.comparator.compare")
    name = type(value).__name__
    if name in allowed and type(value) is getattr(module, name, None):
        return name
    return None


def number(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError("expected a numeric score or threshold")
    value = float(value)
    if math.isfinite(value):
        return value
    if math.isnan(value):
        return "NaN"
    return "Infinity" if value > 0 else "-Infinity"


def encode_threshold(bounds):
    tag = polygraphy_type(bounds, _THRESHOLDS.values())
    if tag is None:
        raise TypeError("expected a supported Polygraphy threshold")
    if tag == "SimpleThreshold":
        return {
            "polygraphy_class": tag,
            "check_error_stat": bounds.check_error_stat,
            "atol": number(bounds.atol),
            "rtol": number(bounds.rtol),
        }
    return {"polygraphy_class": tag, "threshold": number(bounds.threshold)}


def encode_score(value):
    import numpy as np

    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    tag = polygraphy_type(value, _THRESHOLDS)
    if tag is None:
        raise TypeError(
            "expected a boolean comparison verdict or a supported Polygraphy result"
        )
    bounds = encode_threshold(value.thresholds)
    if bounds["polygraphy_class"] != _THRESHOLDS[tag]:
        raise TypeError(f"invalid threshold for {tag}")
    result = {"polygraphy_class": tag, "thresholds": bounds}
    simple = tag == "OutputCompareResult"
    for field, metric in value.metric_values().items():
        result[field] = None if simple and metric is None else number(metric)
    if simple:
        # Only elementwise comparisons need a verdict that cannot be
        # reconstructed from the statistics. Preserve it exactly as recorded.
        stored = value._stored_passed
        if bounds["check_error_stat"] == "elemwise":
            if not isinstance(stored, (bool, np.bool_)):
                raise TypeError("missing elementwise verdict")
            result["passed"] = bool(stored)
        elif stored is not None:
            raise ValueError("unexpected stored verdict for a scalar statistic")
    return result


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
            if config["check_average"]:
                thresholds_for = getattr(self.evaluate, "thresholds_for", None)
                if not callable(thresholds_for):
                    raise TypeError("--check-average requires thresholds_for(name)")
                bounds = encode_threshold(thresholds_for(""))
                if bounds.get("check_error_stat") == "elemwise":
                    raise ValueError("--check-average cannot use an elementwise verdict")
        # A script can explicitly import the upstream type for type checks
        # or additional methods. Plain NumPy scripts need no Polygraphy.
        self.result_type = getattr(
            sys.modules.get("polygraphy.comparator"), "IterationResult", IterationResult
        )

    def iteration(self, outputs, runner_name, runtime):
        return self.result_type(outputs=outputs, runner_name=runner_name, runtime=runtime)

    def postprocess(self, row):
        return named_values(self.transform(row), "outputs")

    def thresholds(self, names):
        lookup = getattr(self.evaluate, "thresholds_for", None)
        if not callable(lookup):
            raise TypeError("check accuracy requires thresholds_for(name)")
        bounds = []
        for name in names:
            try:
                bounds.append(encode_threshold(lookup(name)))
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{name}: {error}") from error
        return bounds

    def compare(self, left, right):
        results = named_values(self.evaluate(left, right), "comparison verdicts")
        for name, value in results.items():
            try:
                results[name] = encode_score(value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{name}: {error}") from error
        return results

    def close(self):
        pass


def create_script(config, load):
    return OutputScripts(config, load)

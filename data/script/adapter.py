# SPDX-License-Identifier: Apache-2.0
"""Read one feed per request from an explicitly selected Python factory."""

from collections.abc import Mapping


class ScriptLoader:
    info = {"inputs": []}

    def __init__(self, config, load):
        factory = load(config)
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


def create_script(config, load):
    return ScriptLoader(config, load)

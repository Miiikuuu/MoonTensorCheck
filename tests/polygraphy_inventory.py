# SPDX-License-Identifier: Apache-2.0
"""Inventory the pinned Polygraphy CLI and decorated definitions without a GPU."""

import argparse
import ast
import json
import re
from pathlib import Path

import polygraphy
from polygraphy.tools.registry import TOOL_REGISTRY

from cli_support import ROOT


def commands(parser, prefix=""):
    """Group option aliases by action. Count a command parser only once."""
    groups = []
    children = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                children.setdefault(child, name)
        elif action.option_strings:
            groups.append(action.option_strings)
    if prefix:
        yield prefix, {"leaf": not children, "options": groups}
    for child, name in children.items():
        yield from commands(child, f"{prefix} {name}".strip())


def exports():
    """Locate explicit top-level exports without importing backend SDKs."""
    base = Path(polygraphy.__file__).parent
    areas = {}
    for path in sorted(base.rglob("*.py")):
        rel = path.relative_to(base)
        if rel.parts[0] == "tools":
            continue
        for node in ast.parse(path.read_text(encoding="utf8")).body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if any(
                isinstance(decorator, ast.Call)
                and ast.unparse(decorator.func) in {"mod.export", "export"}
                for decorator in node.decorator_list
            ):
                areas.setdefault(rel.parent.as_posix(), []).append(
                    {"name": node.name, "file": rel.as_posix(), "line": node.lineno}
                )
    return areas


def cli_literals():
    """A quoted spelling is a search hint. It says nothing about its semantics."""
    for path in (ROOT / "cmd").rglob("*.mbt"):
        if path.name.endswith("test.mbt"):
            continue
        for line in path.read_text(encoding="utf8").splitlines():
            if not line.lstrip().startswith(("//", "#|")):
                yield from re.findall(r'"(--[a-zA-Z0-9-]+)"', line)


def inventory():
    root = argparse.ArgumentParser()
    subs = root.add_subparsers()
    for tool in TOOL_REGISTRY:
        tool.setup_parser(subs)
    paths = dict(commands(root))
    groups = {
        tuple(flag for flag in action if flag.startswith("--"))
        for info in paths.values()
        for action in info["options"]
    }
    flags = {flag for group in groups for flag in group}
    literals = set(cli_literals())
    return {
        "polygraphy": polygraphy.__version__,
        "commands": paths,
        "long_options": sorted(flags),
        "unmatched_spellings": sorted(flags - literals),
        "unmatched_groups": sorted(g for g in groups if g and literals.isdisjoint(g)),
        "exports": exports(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include all aliases and locations")
    args = parser.parse_args()
    result = inventory()
    if args.json:
        print(json.dumps(result, indent=2))
        return
    leaves = [name for name, info in result["commands"].items() if info["leaf"]]
    areas = result["exports"]
    total = sum(map(len, areas.values()))
    print(f"Polygraphy {result['polygraphy']} — {len(leaves)} leaf commands")
    print(" | ".join(leaves))
    print(f"{total} decorated definitions in {len(areas)} source directories")
    print(f"{len(result['long_options'])} long options across command parsers")
    print(f"{len(result['unmatched_spellings'])} spellings absent from quoted CLI literals")
    print("Groups with no matching long spelling (source search only)")
    for group in result["unmatched_groups"]:
        print("  " + " / ".join(group))


if __name__ == "__main__":
    main()

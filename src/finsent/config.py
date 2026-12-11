"""YAML configuration with single inheritance.

A config may name a parent with ``extends: <path>`` (relative to the config's own directory, or
absolute); the parent is loaded first and the child is deep-merged on top of it. Mappings merge
key by key, every other value (lists included) is replaced. Private configs holding the dataset's
column names extend ``configs/default.yaml`` and are kept out of version control.

The evaluation settings live in the ``experiment`` section. Configs written before it was renamed
call it ``tier1``; :func:`load_config` reads that name too.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """Recursive merge of ``override`` into a copy of ``base``; non-mapping values are replaced."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, resolving its ``extends`` chain."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if "tier1" in cfg:  # former name of the ``experiment`` section
        cfg["experiment"] = deep_merge(cfg.get("experiment") or {}, cfg.pop("tier1"))
    if parent:
        cfg = deep_merge(load_config(path.parent / parent), cfg)
    return cfg


def paths(cfg: dict) -> dict[str, Path]:
    """The ``paths`` section as :class:`~pathlib.Path` objects.

    ``processed_dir``: prepared posts, teacher scores, token cache (private).
    ``output_dir``: per-run metrics, predictions and weights (private).
    ``results_dir``: aggregate tables and figures only (publishable).
    """
    return {k: Path(v) for k, v in cfg["paths"].items()}

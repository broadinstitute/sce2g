"""Enhancer-gene predictions from single-cell chromatin accessibility and gene expression."""

from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("sce2g")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0"

_SUBMODULES = (
    "io",
    "reference",
    "elements",
    "matrix",
    "rna",
    "kendall",
    "background",
    "arc",
    "features",
    "model",
    "predict",
    "train",
    "qc",
    "pipeline",
)


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f"sce2g.{name}")
    raise AttributeError(f"module 'sce2g' has no attribute {name!r}")

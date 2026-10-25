"""Activity-by-Contact (ABC) model of enhancer-gene regulation."""

from importlib import import_module

from sce2g import __version__

_SUBMODULES = (
    "activity",
    "cli",
    "contact",
    "datasets",
    "io",
    "peaks",
    "pipeline",
    "pl",
    "predict",
    "qc",
    "reference",
    "regions",
    "sc",
    "score",
    "signal",
)

__all__ = ["__version__", *_SUBMODULES]


def __getattr__(name: str):
    """Import submodules on first access."""
    if name in _SUBMODULES:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List public names."""
    return sorted(__all__)

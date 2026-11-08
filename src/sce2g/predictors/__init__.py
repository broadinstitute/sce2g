"""Predictors: element-gene feature columns computed for the pairs of a cluster.

A predictor is a module of this package with:

- ``COLUMNS``: the columns it computes;
- ``NEEDS``: the :class:`Inputs` fields it reads;
- ``VERSION``: increased whenever its results change;
- ``AGGREGATE`` and ``FILL``: per column, how values of several pairs are combined (``max``,
  ``mean``, ``sum``) and the value of pairs without one (a number or ``"mean"``);
- ``PARAMS``: its parameters and their defaults;
- ``USES`` (optional): columns of other predictors it reads; they are computed first and added
  to ``inputs.pairs``;
- ``CACHE`` (optional, default true): whether the feature store saves its columns; false for
  predictors that only copy or join stored inputs;
- ``compute(inputs, **params)``: a DataFrame with one row per pair of ``inputs.pairs`` and the
  columns of ``COLUMNS`` it can compute from the inputs.

A new predictor is a new module listed in ``MODULES`` (see ``_template.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import pandas as pd

from sce2g.predictors import (
    abc_scores,
    arc_e2g,
    arc_z,
    ctcf_motif,
    expression,
    gene_classes,
    kendall,
    kendall_z,
    n_elements_between,
    n_tss_between,
    nearby_elements,
)

MODULES = (
    abc_scores,
    n_elements_between,
    n_tss_between,
    nearby_elements,
    gene_classes,
    expression,
    kendall,
    arc_e2g,
    kendall_z,
    arc_z,
    ctcf_motif,
)
REGISTRY = {column: module for module in MODULES for column in module.COLUMNS}


@dataclass
class Inputs:
    """What predictors are computed from, for one cluster.

    ``pairs`` are the element-gene pairs (one row each, with the ABC columns); ``elements`` the
    candidate elements; ``tss`` the TSS regions; ``genes`` the genes by ``gene_id``, with their
    classes and, with RNA data, their RNA metrics; ``kendall`` the peak-gene Kendall
    correlations (RNA data only).
    """

    pairs: pd.DataFrame
    elements: pd.DataFrame | None = None
    tss: pd.DataFrame | None = None
    chrom_sizes: Mapping[str, int] | None = None
    genes: pd.DataFrame | None = None
    kendall: pd.DataFrame | None = None


def compute(
    inputs: Inputs, columns: Sequence[str], params: Mapping[str, object] | None = None
) -> pd.DataFrame:
    """The ``columns`` for ``inputs.pairs``, each predictor run once.

    ``params`` are passed to the predictors that take them. Columns no predictor provides raise
    a ValueError; columns a predictor cannot compute from these inputs are left out.
    """
    unknown = [c for c in columns if c not in REGISTRY]
    if unknown:
        raise ValueError(f"no predictor computes {unknown}; available: {sorted(REGISTRY)}")
    params = dict(params or {})
    out = pd.DataFrame(index=pd.RangeIndex(len(inputs.pairs)))
    for module in dict.fromkeys(REGISTRY[c] for c in columns):
        kwargs = {k: params.get(k, v) for k, v in module.PARAMS.items()}
        values = module.compute(
            with_uses(inputs, module, compute(inputs, uses(module), params)), **kwargs
        )
        for column in columns:
            if REGISTRY[column] is module and column in values:
                out[column] = values[column].to_numpy()
    return out


def defaults(columns: Sequence[str]) -> dict:
    """Default parameters of the predictors computing ``columns`` and of those they use."""
    out = {}
    for module in dict.fromkeys(REGISTRY[c] for c in columns if c in REGISTRY):
        out |= defaults(uses(module)) | module.PARAMS
    return out


def uses(module) -> tuple[str, ...]:
    """Columns of other predictors that ``module`` reads."""
    return getattr(module, "USES", ())


def with_uses(inputs: Inputs, module, columns: pd.DataFrame) -> Inputs:
    """``inputs`` with the ``columns`` used by ``module`` added to the pairs."""
    if not uses(module):
        return inputs
    pairs = inputs.pairs.reset_index(drop=True).drop(columns=list(columns.columns), errors="ignore")
    return replace(inputs, pairs=pd.concat([pairs, columns], axis=1))

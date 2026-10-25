"""Feature store: a cluster's pairs, the inputs of the predictors and their columns, on disk.

A store is a results folder (see :mod:`sce2g.outputs`) with:

- ``pairs.parquet``: the element-gene pairs (one row each) with the ABC columns;
- ``elements.parquet``, ``genes.parquet`` and ``tss.parquet``: the candidate elements, the genes
  (with their classes and, with RNA, their RNA metrics) and the TSS regions, so new predictors
  run without recomputing peaks, ABC or Kendall;
- ``features/<name>.parquet``: the columns of one predictor, or of one table added with
  :meth:`Store.add_features`, in the row order of ``pairs.parquet``;
- ``provenance.json``: where the pairs come from, the chromosome sizes, and the version and
  parameters of each predictor (or the source file and checksum of each added table).

Columns are recomputed only when missing or when their predictor's version or parameters change.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import sce2g
from sce2g import features, outputs, predictors
from sce2g.abc import _intervals
from sce2g.features import GENE

TABLES = ("elements", "genes", "tss")
ARC = (predictors.arc_e2g, predictors.expression)  # computed when the store is made


class Store:
    """A feature store directory (see the module documentation)."""

    def __init__(self, root):
        self.root = Path(root)
        self._inputs = None

    @classmethod
    def create(cls, root, inputs: predictors.Inputs, source: Mapping[str, object]) -> Store:
        """Write the pairs and inputs of a cluster; ``source`` describes where they come from.

        With RNA data (``inputs.arc``), the Kendall, ARC-E2G and RNA columns are computed and
        saved too, as the ARC table itself is not kept.
        """
        store = cls(root)
        (store.root / "features").mkdir(parents=True, exist_ok=True)
        pairs = outputs.pairs(inputs.pairs.reset_index(drop=True))
        pairs.to_parquet(store.root / "pairs.parquet", compression="zstd")
        for name in TABLES:
            table = getattr(inputs, name)
            if table is not None:
                path = store.root / f"{name}.parquet"
                table.reset_index(drop=True).to_parquet(path, compression="zstd")
        provenance = {
            "sce2g": sce2g.__version__,
            "source": dict(source),
            "chrom_sizes": dict(inputs.chrom_sizes or {}),
            "features": {},
        }
        store._write_provenance(provenance)
        store._inputs = predictors.Inputs(**{**inputs.__dict__, "pairs": pairs})
        if inputs.arc is not None:
            store.features([c for module in ARC for c in module.COLUMNS])
        store._inputs.arc = None
        return store

    @property
    def provenance(self) -> dict:
        """Contents of ``provenance.json``."""
        return json.loads((self.root / "provenance.json").read_text())

    def inputs(self) -> predictors.Inputs:
        """The predictor inputs saved in the store."""
        if self._inputs is None:
            tables = {
                name: pd.read_parquet(path)
                for name in TABLES
                if (path := self.root / f"{name}.parquet").exists()
            }
            sizes = self.provenance["chrom_sizes"]
            pairs = pd.read_parquet(self.root / "pairs.parquet")
            self._inputs = predictors.Inputs(pairs, chrom_sizes=sizes, **tables)
        return self._inputs

    def features(
        self, columns: Sequence[str], params: Mapping[str, object] | None = None
    ) -> pd.DataFrame:
        """The ``columns`` for every pair, computing only those missing or out of date.

        Columns added with :meth:`add_features` are read as they are; the others come from the
        predictors, with ``params`` passed to those that take them.
        """
        provenance = self.provenance
        added = {
            c: name for name, entry in provenance.get("added", {}).items() for c in entry["columns"]
        }
        out = pd.DataFrame(index=pd.RangeIndex(self.n_pairs()))
        wanted = [c for c in columns if c not in added]
        unknown = [c for c in wanted if c not in predictors.REGISTRY]
        if unknown:
            raise ValueError(f"no predictor or added table provides {unknown}")
        for module in dict.fromkeys(predictors.REGISTRY[c] for c in wanted):
            name = module.__name__.rsplit(".", 1)[-1]
            used = {k: (params or {}).get(k, v) for k, v in module.PARAMS.items()}
            entry = {"version": module.VERSION, "params": used}
            path = self.root / "features" / f"{name}.parquet"
            cached = provenance["features"].get(name)
            if not getattr(module, "CACHE", True):
                table = module.compute(self.inputs(), **used)
            elif not path.exists() or cached is None or {k: cached[k] for k in entry} != entry:
                table = module.compute(self.inputs(), **used)
                table.to_parquet(path, compression="zstd")
                provenance["features"][name] = {**entry, "columns": list(table.columns)}
                self._write_provenance(provenance)
            else:
                table = pd.read_parquet(path)
            for column in wanted:
                if predictors.REGISTRY[column] is module and column in table:
                    out[column] = table[column].to_numpy()
        for column in columns:
            if column in added:
                out[column] = pd.read_parquet(
                    self.root / "features" / f"added_{added[column]}.parquet"
                )[column].to_numpy()
        return out[[c for c in columns if c in out]]

    def table(
        self, feature_table: pd.DataFrame, params: Mapping[str, object] | None = None
    ) -> pd.DataFrame:
        """Pairs with the core columns and the features of a model's ``feature_table``."""
        pairs = pd.read_parquet(self.root / "pairs.parquet")
        cols = features.input_columns(feature_table)
        core = [c for c in features.CORE if c in pairs and c not in cols]
        merged = pd.concat([pairs[core], self.features(cols, params)], axis=1)
        return features.final_features(merged, feature_table)

    def add_features(
        self,
        table: pd.DataFrame,
        name: str,
        *,
        columns: Sequence[str] | None = None,
        aggregate: str | Mapping[str, str] = "mean",
        fill: float | Mapping[str, float] | None = None,
        source=None,
    ) -> list[str]:
        """Add columns of ``table`` to the pairs; returns the column names added.

        ``table`` is keyed by pair (``chr``, ``start``, ``end``, ``gene_id``), by
        element (``chr``, ``start``, ``end``) or by gene (``gene_id``, one row per
        gene). Its other columns are the values, unless ``columns`` names them. Pair and element
        tables are matched by overlap, and the values of several overlapping rows are combined
        with ``aggregate`` (``mean``, ``max``, ``min``, ``sum``); pairs without a match get
        ``fill`` (default: left missing; :mod:`sce2g.evaluate` then uses 0 unless told
        otherwise). ``source`` (a path) is recorded with its checksum. The table is saved in the
        store under ``name``, replacing a table of the same name (see :meth:`remove_features`).
        """
        keys = [c for c in ("chr", "start", "end", GENE) if c in table]
        columns = list(columns or [c for c in table.columns if c not in keys])
        how = aggregate if isinstance(aggregate, Mapping) else dict.fromkeys(columns, aggregate)
        pairs = pd.read_parquet(self.root / "pairs.parquet", columns=["chr", "start", "end", GENE])
        if keys == [GENE]:
            if table[GENE].duplicated().any():
                raise ValueError("duplicate gene_id values: give one row per gene")
            rows = pd.Index(table[GENE]).get_indexer(pairs[GENE])
            values = pd.DataFrame(
                {c: table[c].reset_index(drop=True).reindex(rows).to_numpy() for c in columns}
            )
            kind = "gene"
        elif keys[:3] == ["chr", "start", "end"]:
            kind = "pair" if GENE in keys else "element"
            values = _overlap_values(
                pairs, table.reset_index(drop=True), columns, how, by_gene=kind == "pair"
            )
        else:
            raise ValueError("table needs chr/start/end (element or pair) or gene_id columns")
        fills = fill if isinstance(fill, Mapping) else dict.fromkeys(columns, fill)
        for column, value in fills.items():
            if value is not None:
                values[column] = values[column].fillna(value)
        provenance = self.provenance
        if name in provenance.get("added", {}):
            warnings.warn(f"replacing the added table {name!r}", stacklevel=2)
        values.to_parquet(self.root / "features" / f"added_{name}.parquet", compression="zstd")
        entry = {"key": kind, "columns": columns, "aggregate": how, "fill": fills}
        if source is not None:
            entry |= {"source": str(source), "sha256": _sha256(source)}
        provenance.setdefault("added", {})[name] = entry
        self._write_provenance(provenance)
        return columns

    def remove_features(self, name: str) -> None:
        """Remove a table added with :meth:`add_features`."""
        provenance = self.provenance
        if name not in provenance.get("added", {}):
            raise KeyError(f"no added table {name!r}")
        (self.root / "features" / f"added_{name}.parquet").unlink(missing_ok=True)
        del provenance["added"][name]
        self._write_provenance(provenance)

    def n_pairs(self) -> int:
        """Number of pairs."""
        import pyarrow.parquet as pq

        return pq.ParquetFile(self.root / "pairs.parquet").metadata.num_rows

    def _write_provenance(self, provenance: dict) -> None:
        (self.root / "provenance.json").write_text(
            json.dumps(provenance, indent=1, default=str) + "\n"
        )


def _overlap_values(pairs, table, columns, how, *, by_gene) -> pd.DataFrame:
    if by_gene:
        ia, ib = features._overlap_by_gene(pairs, table)
    else:
        ia, ib = _intervals.overlap_pairs(
            pairs[["chr", "start", "end"]], table[["chr", "start", "end"]]
        )
    hits = pd.DataFrame({"_row": ia})
    for column in columns:
        hits[column] = table[column].to_numpy()[ib]
    agg = features.aggregate_hits(hits, how)
    out = pd.DataFrame(index=pd.RangeIndex(len(pairs)))
    for column in columns:
        values = np.full(len(pairs), np.nan)
        values[agg.index.to_numpy()] = agg[column].to_numpy(np.float64)
        out[column] = values
    return out


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

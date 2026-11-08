"""Feature store: a cluster's pairs, the inputs of the predictors and their columns, on disk.

A store is a results folder (see :mod:`sce2g.outputs`) with:

- ``pairs.parquet``: the element-gene pairs (one row each) with the ABC columns;
- ``elements.parquet``, ``genes.parquet``, ``tss.parquet`` and, with RNA, ``kendall.parquet``:
  the candidate elements, the genes (with their classes and, with RNA, their RNA metrics), the
  TSS regions and the peak-gene Kendall correlations, so new predictors run without recomputing
  peaks, ABC or Kendall;
- ``features/<name>.parquet``: the columns of one predictor, or of one table added with
  :meth:`Store.add_features`, in the row order of ``pairs.parquet``;
- ``provenance.json``: where the pairs come from, the chromosome sizes, and the version and
  parameters of each predictor (or the source file and checksum of each added table).

Columns are recomputed only when missing or when their predictor's version or parameters change.
Files are written under a temporary name and renamed into place, and changes to
``provenance.json`` hold an exclusive lock on ``.lock``, so several processes can read and add
features to one store at once (the lock needs a file system with ``flock``).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import sce2g
from sce2g import features, outputs, predictors
from sce2g.abc import _intervals
from sce2g.features import GENE

TABLES = ("elements", "genes", "tss", "kendall")
KENDALL = ["chr", "start", "end", "peak_id", "gene_name", GENE, "kendall"]


class Store:
    """A feature store directory (see the module documentation)."""

    def __init__(self, root):
        self.root = Path(root)
        self._inputs = None

    @classmethod
    def create(cls, root, inputs: predictors.Inputs, source: Mapping[str, object]) -> Store:
        """Write the pairs and inputs of a cluster; ``source`` describes where they come from.

        An existing store in ``root`` is replaced: its computed columns and added tables are
        removed (with a warning for added tables, which are not recomputed).
        """
        store = cls(root)
        (store.root / "features").mkdir(parents=True, exist_ok=True)
        pairs = outputs.pairs(inputs.pairs.reset_index(drop=True))
        with store._lock():
            if (store.root / "provenance.json").exists():
                added = list(store.provenance.get("added", {}))
                if added:
                    warnings.warn(
                        f"{root}: removing the added tables {added}; add them again", stacklevel=2
                    )
                for path in (store.root / "features").glob("*.parquet"):
                    path.unlink()
            _write_parquet(pairs, store.root / "pairs.parquet")
            for name in TABLES:
                table = getattr(inputs, name)
                path = store.root / f"{name}.parquet"
                if table is None:
                    path.unlink(missing_ok=True)
                    continue
                if name == "kendall":
                    table = table[KENDALL]
                _write_parquet(table.reset_index(drop=True), path)
            provenance = {
                "sce2g": sce2g.__version__,
                "source": dict(source),
                "chrom_sizes": dict(inputs.chrom_sizes or {}),
                "features": {},
            }
            store._write_provenance(provenance)
        store._inputs = predictors.Inputs(**{**inputs.__dict__, "pairs": pairs})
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
        predictors, with ``params`` passed to those that take them (default: the predictor
        defaults). Columns computed with other parameters are recomputed.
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
            cached = provenance["features"].get(name)
            used = self._params(module, params)
            entry = self._entry(module, params)
            path = self.root / "features" / f"{name}.parquet"
            if not getattr(module, "CACHE", True):
                table = module.compute(self._inputs_for(module, params), **used)
            elif not path.exists() or cached is None or {k: cached.get(k) for k in entry} != entry:
                table = module.compute(self._inputs_for(module, params), **used)
                with self._lock():
                    _write_parquet(table, path)
                    provenance = (
                        self.provenance
                    )  # used columns, or another process, may have written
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

    def _params(self, module, params: Mapping[str, object] | None) -> dict:
        """Parameters of ``module``: given, else its defaults."""
        return {k: (params or {}).get(k, v) for k, v in module.PARAMS.items()}

    def _entry(self, module, params: Mapping[str, object] | None) -> dict:
        """Version and parameters of ``module`` and of the predictors whose columns it uses."""
        entry = {"version": module.VERSION, "params": self._params(module, params)}
        used = dict.fromkeys(predictors.REGISTRY[c] for c in predictors.uses(module))
        if used:
            entry["uses"] = {m.__name__.rsplit(".", 1)[-1]: self._entry(m, params) for m in used}
        return entry

    def _inputs_for(self, module, params: Mapping[str, object] | None) -> predictors.Inputs:
        """The inputs, with the columns ``module`` uses added to the pairs."""
        columns = (
            self.features(predictors.uses(module), params) if predictors.uses(module) else None
        )
        return predictors.with_uses(self.inputs(), module, columns)

    def table(
        self, feature_table: pd.DataFrame, params: Mapping[str, object] | None = None
    ) -> pd.DataFrame:
        """Pairs with the core columns and the features of a model's ``feature_table``."""
        merged = self.inputs_table(features.input_columns(feature_table), params)
        return features.final_features(merged, feature_table)

    def inputs_table(
        self, columns: Sequence[str], params: Mapping[str, object] | None = None
    ) -> pd.DataFrame:
        """Pairs with the core columns and the predictor (or added) ``columns``."""
        pairs = pd.read_parquet(self.root / "pairs.parquet")
        core = [c for c in features.CORE if c in pairs and c not in columns]
        return pd.concat([pairs[core], self.features(columns, params)], axis=1)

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
        entry = {"key": kind, "columns": columns, "aggregate": how, "fill": fills}
        if source is not None:
            entry |= {"source": str(source), "sha256": _sha256(source)}
        with self._lock():
            provenance = self.provenance
            if name in provenance.get("added", {}):
                warnings.warn(f"replacing the added table {name!r}", stacklevel=2)
            _write_parquet(values, self.root / "features" / f"added_{name}.parquet")
            provenance.setdefault("added", {})[name] = entry
            self._write_provenance(provenance)
        return columns

    def remove_features(self, name: str) -> None:
        """Remove a table added with :meth:`add_features`."""
        with self._lock():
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
        path = self.root / "provenance.json"
        temporary = _temporary(path)
        temporary.write_text(json.dumps(provenance, indent=1, default=str) + "\n")
        os.replace(temporary, path)

    def _lock(self):
        """The store's lock file, held exclusively until it is closed."""
        lock = open(self.root / ".lock", "a")  # noqa: SIM115 (closed by the caller's with)
        fcntl.flock(lock, fcntl.LOCK_EX)
        return lock


def _temporary(path: Path) -> Path:
    """A temporary name next to ``path``, unique to this process."""
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def _write_parquet(table: pd.DataFrame, path: Path) -> None:
    """Write ``table`` to ``path`` under a temporary name, then rename it into place."""
    temporary = _temporary(path)
    table.to_parquet(temporary, compression="zstd")
    os.replace(temporary, path)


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

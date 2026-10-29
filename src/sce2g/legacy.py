"""Names of legacy ABC, ENCODE_rE2G and scE2G tables, models and configs, and converters."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd

# legacy column -> sce2g column; None: not kept (derivable or constant)
PAIRS = {
    "name": "element_id",
    "class": "element_class",
    "activity_base": "element_activity",
    "activity_base_enh": None,
    "activity_base_squared_enh": None,
    "normalized_dhs_enh": "element_dhs_normalized",
    "normalized_atac_enh": "element_atac_normalized",
    "normalized_h3k27ac_enh": "element_h3k27ac_normalized",
    "TargetGene": "gene_name",
    "TargetGeneEnsembl_ID": "gene_id",
    "TargetGeneTSS": "gene_tss",
    "TargetGeneExpression": "gene_expression",
    "TargetGeneIsExpressed": "gene_is_expressed",
    "TargetGenePromoterActivityQuantile": "promoter_activity_quantile",
    "normalized_dhs_prom": "promoter_dhs_rpkm_quantile",
    "normalized_atac_prom": "promoter_atac_rpkm_quantile",
    "normalized_h3k27ac_prom": "promoter_h3k27ac_rpkm_quantile",
    "isSelfPromoter": "is_self_promoter",
    "isSelfGenic": "is_self_genic",
    "powerlaw_contact": None,
    "powerlaw_contact_reference": None,
    "hic_contact": "hic_contact",
    "hic_contact_pl_scaled": None,
    "hic_pseudocount": None,
    "hic_contact_pl_scaled_adj": "contact",
    "hic_contact_squared": None,
    "ABC.Score.Numerator": "abc_numerator",
    "ABC.Score": "abc_score",
    "powerlaw.Score.Numerator": None,
    "powerlaw.Score": "powerlaw_abc_score",
    "CellType": None,
}
ELEMENTS = {
    "name": "element_id",
    "class": "element_class",
    "isPromoterElement": None,
    "isGenicElement": None,
    "isIntergenicElement": None,
    "promoterSymbol": "overlapping_promoters",
    "genicSymbol": "overlapping_genes",
    "normalized_dhs": "element_dhs_normalized",
    "normalized_atac": "element_atac_normalized",
    "normalized_h3K27ac": "element_h3k27ac_normalized",
    "activity_base": "element_activity",
    "activity_base_no_qnorm": None,
    "cellType": None,
    "CellType": None,
}
GENES = {
    "name": "gene_name",
    "score": None,
    "Ensembl_ID": "gene_id",
    "tss": "gene_tss",
    "Expression": "gene_expression",
    "Expression.quantile": "gene_expression_quantile",
    "is_ue": "gene_is_ubiquitous",
    "cellType": None,
    "CellType": None,
    "PromoterActivityQuantile": "promoter_activity_quantile",
    "isExpressed": "gene_is_expressed",
    "symbol": None,
}
# scE2G tables and model features
FEATURES = {
    "numCandidateEnhGene": "n_elements_between",
    "numTSSEnhGene": "n_tss_between",
    "numNearbyEnhancers": "n_nearby_elements",
    "sumNearbyEnhancers": "nearby_activity",
    "is_ubiquitous_uniform": "gene_is_ubiquitous_uniform",
    "ubiqExpressed": "gene_is_ubiquitous_uniform",
    "P2PromoterClass": "promoter_is_p2",
    "ABC.Numerator": "abc_numerator",
    "ABC.Denominator": None,  # 1 / abc_denominator
    "normalizedATAC_prom": "promoter_atac_rpkm_quantile",
    "normalizedATAC_enh": "element_atac_normalized",
    "contactFrequency": "contact",
    "Kendall": "kendall",
    "ARC.E2G.Score": "arc_e2g_score",
    "RNA_meanLogNorm": "rna_mean_log_norm",
    "mean_log_normalized_rna": "rna_mean_log_norm",
    "RNA_pseudobulkTPM": "rna_tpm",
    "RnaPseudobulkTPM": "rna_tpm",
    "RNA_percentCellsDetected": "rna_pct_cells",
    "RnaDetectedPercent": "rna_pct_cells",
    "E2G.Score": "e2g_score",
    "E2G.Score.qnorm": "e2g_score_qnorm",
    "E2G.Score.qnorm.ignoreTPM": None,
    "E2G.Score.cv": "e2g_score_cv",
    "E2G.Score.cv.qnorm": "e2g_score_cv_qnorm",
    "E2G.Score.cv.qnorm.ignoreTPM": None,
    "PeakName": "peak_id",
    "PairName": None,
    "in_RNA_matrix": "gene_is_in_rna",
    "removed_by_TPM": None,
    "removed_by_promoter_activity": None,
    "considered_for_predictions": None,
    # ABC gene statistics
    "geneIsExpressed": "gene_is_expressed",
    "geneFailed": "gene_is_unscored",
    "nEnhancersConsidered": "n_elements",
    "nDistalEnhancersPredicted": "n_distal_links",
}
GENE_CLASSES = {"TargetGene": "gene_name", "gene_chr": "chr", "gene_tss500bp": None}
TABLES = {
    "pairs": {**PAIRS, **FEATURES},
    "elements": {**ELEMENTS, **FEATURES},
    "genes": {**GENES, **FEATURES},
    "gene_classes": {**GENE_CLASSES, **FEATURES},
    "gene_names": {"gene_ref_name": "gene_name", "Ensembl_ID": "gene_id"},
    "crispr": {k: v for k, v in {**PAIRS, **FEATURES}.items() if k not in ("name", "class")},
    "qnorm": {
        "enh_class": "element_class",
        "DHS.RPM": "dhs_rpm",
        "ATAC.RPM": "atac_rpm",
        "H3K27ac.RPM": "h3k27ac_rpm",
    },
}
_SIGNAL = re.compile(r"^(DHS|ATAC|H3K27ac)\.(RPM|RPKM)(\.quantile)?(\.TSS1Kb)?$")
_ASSAY = re.compile(r"^(DHS|ATAC|H3K27ac)\.")


def column(name: str, table: str = "pairs") -> str | None:
    """The sce2g name of a legacy column of a table (a key of ``TABLES``).

    None when sce2g does not keep the column; names that need no change are returned as is.
    """
    names = TABLES[table]
    if name in names:
        return names[name]
    match = _SIGNAL.match(name)
    if match:
        assay, measure, quantile, tss = match.groups()
        entity = "promoter" if tss else {"elements": "element", "genes": "gene"}.get(table, table)
        return f"{entity}_{assay.lower()}_{measure.lower()}{'_quantile' if quantile else ''}"
    if _ASSAY.match(name) or name.endswith(".Expression"):
        return None  # per-file signal and expression columns
    return name


def rename(df: pd.DataFrame, table: str = "pairs") -> pd.DataFrame:
    """A legacy table with sce2g column names, without the columns sce2g does not keep.

    In pair tables without Hi-C, the powerlaw contact is ``contact`` and the powerlaw score
    (equal to the ABC score) is left out.
    """
    if table == "pairs" and "powerlaw_contact" in df and "hic_contact_pl_scaled_adj" not in df:
        df = df.drop(columns="powerlaw.Score", errors="ignore")
        df = df.rename(columns={"powerlaw_contact": "hic_contact_pl_scaled_adj"})
    names = {c: column(c, table) for c in df.columns}
    kept = pd.Series({c: new for c, new in names.items() if new is not None})
    kept = kept[~kept.duplicated()]  # e.g. normalized_atac and normalizedATAC_enh
    return df[list(kept.index)].rename(columns=dict(kept))


def convert_table(
    source: str | Path, target: str | Path, table: str, genes: pd.DataFrame | None = None
) -> Path:
    """Write a legacy tab-separated table (e.g. ``gene_classes.tsv.gz``) with sce2g names.

    Gene classes also need ``genes`` (see :func:`sce2g.abc.io.read_genes`) for their gene IDs
    (:func:`gene_classes_by_id`).
    """
    df = rename(pd.read_csv(source, sep="\t"), table)
    if table == "gene_classes":
        if genes is None:
            raise ValueError("gene classes need genes, to find their gene IDs")
        df = gene_classes_by_id(df, genes)
    df.to_csv(target, sep="\t", index=False)
    return Path(target)


def gene_classes_by_id(classes: pd.DataFrame, genes: pd.DataFrame) -> pd.DataFrame:
    """Gene classes keyed by gene name, with the ``gene_id`` of that name and chromosome in ``genes``.

    Classes of names not in ``genes`` are dropped.
    """
    ids = genes[["gene_name", "chr", "gene_id"]].drop_duplicates("gene_id")
    out = classes.merge(ids, on=["gene_name", "chr"]).drop_duplicates("gene_id")
    return out[["gene_id", *classes.columns]].reset_index(drop=True)


def convert_model(source: str | Path, target: str | Path) -> Path:
    """Write a legacy scE2G model directory as an sce2g model directory.

    ``source`` holds ``feature_table.tsv``, ``qnorm_reference.tsv.gz`` and either the legacy
    scikit-learn pickles (``model.pkl``, ``cv_models/model_test_<chr>.pkl``,
    ``score_threshold_<t>``, ``tpm_threshold_<t>``; reading them needs scikit-learn) or their
    coefficients in ``model.json``.
    """
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    table = feature_table(pd.read_csv(source / "feature_table.tsv", sep="\t"))
    table.to_csv(target / "feature_table.tsv", sep="\t", index=False)
    if (source / "model.json").exists():
        spec = json.loads((source / "model.json").read_text())
    elif (source / "model.pkl").exists():
        spec = _pickled_model(source)
    else:
        raise FileNotFoundError(f"{source}: no model.pkl or model.json")
    spec["feature_names_in"] = [_feature(f) for f in spec["feature_names_in"]]
    spec.setdefault("params", {"anchor": "far"})
    for cv in spec["cv"].values():
        cv["feature_names_in"] = [_feature(f) for f in cv["feature_names_in"]]
    (target / "model.json").write_text(json.dumps(spec, indent=1) + "\n")
    shutil.copyfile(source / "qnorm_reference.tsv.gz", target / "qnorm_reference.tsv.gz")
    return target


def _pickled_model(source: Path) -> dict:
    def coefficients(path: Path) -> dict:
        import pickle

        with open(path, "rb") as f:
            model = pickle.load(f)
        return {
            "coef": [float(c) for c in model.coef_[0]],
            "intercept": float(model.intercept_[0]),
            "feature_names_in": [str(n) for n in getattr(model, "feature_names_in_", [])],
        }

    score = next(source.glob("score_threshold_*")).name.removeprefix("score_threshold_")
    tpm = next(source.glob("tpm_threshold_*"), None)
    return {
        "name": source.name,
        "source": str(source),
        "epsilon": 0.01,
        "score_threshold": float(score),
        "tpm_threshold": float(tpm.name.removeprefix("tpm_threshold_")) if tpm else 0.0,
        **coefficients(source / "model.pkl"),
        "cv": {
            p.stem.removeprefix("model_test_"): coefficients(p)
            for p in sorted((source / "cv_models").glob("model_test_*.pkl"))
        },
    }


def feature_table(table: pd.DataFrame) -> pd.DataFrame:
    """A legacy model feature table with sce2g column and feature names."""
    return pd.DataFrame(
        {
            "feature": table["feature"].map(_feature),
            "input": table["input_col"].map(_feature),
            "second_input": table["second_input"].map(_feature, na_action="ignore"),
            "aggregate": table["aggregate_function"],
            "fill": table["fill_value"],
            "label": table["nice_name"],
        }
    )


def _feature(name: str) -> str:
    new = column(name)
    if new is None:
        raise ValueError(f"legacy feature {name!r} has no sce2g column")
    return new


def convert_config(source: str | Path, target: str | Path, root: str | Path | None = None) -> Path:
    """Write a legacy scE2G or ABC ``config.yaml`` and its sample table in the sce2g format.

    Legacy relative paths are taken from ``root`` (default: the legacy config's folder); the new
    files hold absolute paths. The sample table is written next to ``target`` as
    ``samples.tsv``; model directories and a quantile-normalization reference in the legacy
    format are converted into ``models/`` and ``qnorm.tsv`` there.
    """
    import yaml

    source, target = Path(source), Path(target)
    root = Path(root or source.parent).resolve()
    with open(source) as f:
        raw = yaml.safe_load(f) or {}
    target.parent.mkdir(parents=True, exist_ok=True)
    if "cell_clusters" in raw:
        config, samples = _sce2g_config(raw, root, target.parent)
    elif "biosamplesTable" in raw:
        config, samples = _abc_config(raw, root, target.parent)
    else:
        raise ValueError(f"{source}: neither a scE2G (cell_clusters) nor an ABC config")
    samples.to_csv(target.parent / "samples.tsv", sep="\t", index=False)
    with open(target, "w") as f:
        yaml.safe_dump({"samples": "samples.tsv", **config}, f, sort_keys=False)
    return target


def _path(root: Path, value) -> str | None:
    if value is None or value == "" or (isinstance(value, float) and pd.isna(value)):
        return None
    return ",".join(v if "://" in v else str(root / v) for v in str(value).split(",") if v)


def _drop_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v is not None and v != {}}


def _sce2g_config(raw: dict, root: Path, out: Path) -> tuple[dict, pd.DataFrame]:
    from sce2g import model

    known = set(model.available())
    table = pd.read_csv(root / raw["cell_clusters"], sep="\t", dtype=str, keep_default_na=False)

    def models(value: str) -> str:
        names = []
        for m in (m for m in value.split(",") if m):
            if Path(m).name in known:
                names.append(Path(m).name)
            else:
                names.append(str(convert_model(root / m, out / "models" / Path(m).name)))
        return ",".join(names)

    def col(name: str) -> pd.Series:
        return table[name] if name in table else pd.Series("", index=table.index)

    def paths(name: str) -> pd.Series:
        return col(name).map(lambda v: _path(root, v))

    _check_hic(table)
    samples = pd.DataFrame(
        {
            "sample": table["cluster"],
            "fragments": paths("atac_frag_file"),
            "rna": paths("rna_matrix_file"),
            "hic": paths("HiC_file"),
            "hic_resolution": col("HiC_resolution"),
            "tss": paths("alt_TSS"),
            "genes": paths("alt_genes"),
            "models": col("model_dir").map(models),
        }
    )

    def existing(key: str) -> str | None:
        path = _path(root, raw.get(key))
        return path if path and Path(path).exists() else None

    reference = {
        "genes": existing("genes"),
        "tss": existing("gene_TSS500"),
        "gtf": existing("gene_annotations"),
    }
    config = {
        "results_dir": _path(root, raw.get("results_dir", "results")),
        "threads": raw.get("threads"),
        "max_cells": raw.get("max_cell_count"),
        "rna_filtered": raw.get("RNA_matrix_filtered"),
        "score_column": column(raw["final_score_col"]) if raw.get("final_score_col") else None,
        "reference": _drop_none(reference),
    }
    return _drop_none(config), samples


def _abc_config(raw: dict, root: Path, out: Path) -> tuple[dict, pd.DataFrame]:
    table = pd.read_csv(root / raw["biosamplesTable"], sep="\t", dtype=str, keep_default_na=False)
    columns = {
        "biosample": "sample", "DHS": "dhs", "ATAC": "atac", "H3K27ac": "h3k27ac",
        "HiC_file": "hic", "HiC_resolution": "hic_resolution", "alt_TSS": "tss",
        "alt_genes": "genes", "expression": "expression", "peaks": "peaks",
    }  # fmt: skip
    _check_hic(table)
    samples = table[[c for c in columns if c in table]].rename(columns=columns)
    for col in samples.columns.drop(["sample", "hic_resolution"], errors="ignore"):
        samples[col] = samples[col].map(lambda v: _path(root, v))
    ref = raw.get("ref") or {}
    macs = raw.get("params_macs") or {}
    cand = raw.get("params_candidate") or {}
    neigh = raw.get("params_neighborhoods") or {}
    pred = raw.get("params_predict") or {}
    filt = raw.get("params_filter_predictions") or {}
    flags = pred.get("flags", "--scale_hic_using_powerlaw") or ""
    qnorm = _path(root, ref.get("qnorm"))
    if qnorm is not None:
        qnorm = str(convert_table(qnorm, out / "qnorm.tsv", "qnorm"))
    gencode = ref.get("gencode")
    if gencode is not None and not str(gencode).isdigit():
        gencode = _path(root, gencode)
    config = {
        "results_dir": _path(root, raw.get("results_dir", "results")),
        "threads": macs.get("threads"),
        "reference": _drop_none(
            {
                "chrom_sizes": _path(root, ref.get("chrom_sizes")),
                "exclusion_list": _path(
                    root, ref.get("regions_exclusion_list") or ref.get("regions_blocklist")
                ),
                "genes": _path(root, ref.get("genes")),
                "tss": _path(root, ref.get("genome_tss")),
                "gencode": gencode,
                "gene_types": ref.get("gene_types"),
                "ubiquitous_genes": _path(root, ref.get("ubiquitous_genes")),
                "qnorm": qnorm,
                "abc_thresholds": _path(root, ref.get("abc_thresholds")),
            }
        ),
        "peaks": _drop_none(
            {
                "pvalue": macs.get("pval"),
                "genome_size": macs.get("genome_size"),
                "executable": macs.get("executable"),
                "extend": cand.get("peakExtendFromSummit"),
                "n_strongest": cand.get("nStrongestPeaks"),
            }
        ),
        "activity": _drop_none({"use_qnorm": neigh.get("use_qnorm")}),
        "contact": _drop_none(
            {
                "gamma": pred.get("hic_gamma"),
                "scale": pred.get("hic_scale"),
                "pseudocount_distance": pred.get("hic_pseudocount_distance"),
                "scale_hic_using_powerlaw": "--scale_hic_using_powerlaw" in flags,
                "include_chry": pred.get("include_chrY", "--include_chrY" in flags),
            }
        ),
        "links": _drop_none(
            {
                "score_column": column(filt["score_column"]) if "score_column" in filt else None,
                "threshold": filt.get("threshold"),
                "include_self_promoter": filt.get("include_self_promoter"),
                "only_expressed_genes": filt.get("only_expressed_genes"),
            }
        ),
    }
    return _drop_none(config), samples


def _check_hic(table: pd.DataFrame) -> None:
    if "HiC_type" in table:
        other = table.loc[(table["HiC_file"] != "") & ~table["HiC_type"].isin(["", "hic"])]
        if len(other):
            raise ValueError(
                f"HiC_type {other['HiC_type'].iloc[0]!r}: only .hic files are supported"
            )

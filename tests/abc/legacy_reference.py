"""Legacy ABC functions (commit 92ac503), copied for comparison; only NumPy 2 names were updated.

``interp1d`` is SciPy 1.13.1's linear interpolation with extrapolation, which later SciPy
versions compute with a different formula.
"""

import math

import numpy as np
import pandas as pd


def interp1d(x, y, kind="linear", fill_value="extrapolate"):
    assert kind == "linear"
    assert fill_value == "extrapolate"
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ind = np.argsort(x, kind="mergesort")
    x, y = x[ind], y[ind].reshape(-1, 1)

    def call(x_new):
        x_new = np.asarray(x_new, dtype=float)
        x_new_indices = np.searchsorted(x, x_new)
        x_new_indices = x_new_indices.clip(1, len(x) - 1).astype(int)
        lo = x_new_indices - 1
        hi = x_new_indices
        x_lo = x[lo]
        x_hi = x[hi]
        y_lo = y[lo]
        y_hi = y[hi]
        slope = (y_hi - y_lo) / (x_hi - x_lo)[:, None]
        y_new = slope * (x_new - x_lo)[:, None] + y_lo
        return y_new.reshape(x_new.shape)

    return call


def get_powerlaw_at_distance(distances, gamma, scale, min_distance=5000):
    assert gamma > 0
    assert scale > 0
    distances = np.clip(distances, min_distance, np.inf)
    log_dists = np.log(distances + 1)
    powerlaw_contact = np.exp(scale + -1 * gamma * log_dists)
    return powerlaw_contact


def add_records_to_bin_sums(records, bin_sums, start, end):
    for binX, binY, value in records:
        if binX < start or binY > end:
            value /= 2
        if binX == binY:
            bin_sums[binX] += value
        else:
            bin_sums[binX] += value
            bin_sums[binY] += value


def fill_diagonals(df, hic_resolution):
    diagonal_bins = df[df.index.get_level_values("binX") == df.index.get_level_values("binY")]
    search_space_bins = 1
    if hic_resolution < 5000:
        search_space_bins = math.ceil(5000 / hic_resolution)
    for (binX, binX), _ in diagonal_bins.iterrows():
        max_contact = 0
        for i in range(1, search_space_bins + 1):
            left_bin = (binX - i, binX)
            right_bin = (binX, binX + i)
            for bin in [left_bin, right_bin]:
                if bin in df.index:
                    max_contact = max(max_contact, df.loc[bin, "counts"])
        df.loc[(binX, binX), "counts"] = max_contact


def create_df_from_records(records, hic_resolution):
    df = pd.DataFrame(records, columns=["binX", "binY", "counts"])
    df["binX"] = np.floor(df["binX"] / hic_resolution).astype(int)
    df["binY"] = np.floor(df["binY"] / hic_resolution).astype(int)
    df = df.set_index(["binX", "binY"])
    fill_diagonals(df, hic_resolution)
    return df


def compute_score(enhancers, product_terms, prefix, adjust_self_promoters=True):
    scores = np.column_stack(product_terms).prod(axis=1)
    enhancers[prefix + ".Score.Numerator"] = scores
    enhancers[prefix + ".Score"] = enhancers[prefix + ".Score.Numerator"] / enhancers.groupby(
        ["TargetGene", "TargetGeneTSS"]
    )[prefix + ".Score.Numerator"].transform("sum")
    if adjust_self_promoters:
        self_promoters = enhancers[enhancers["isSelfPromoter"]]
        enhancers.loc[self_promoters.index, prefix + ".Score"] = 1
    return enhancers


def run_qnorm(df, qnorm, qnorm_method="rank", separate_promoters=True):
    col_dict = {
        "DHS.RPM": "normalized_dhs",
        "ATAC.RPM": "normalized_atac",
        "H3K27ac.RPM": "normalized_h3K27ac",
    }
    for col in set(df.columns.intersection(col_dict.keys())):
        if col == "ATAC.RPM" and "ATAC.RPM" not in qnorm.columns:
            qnorm["ATAC.RPM"] = qnorm["DHS.RPM"]
        for enh_class in ["promoter", "nonpromoter"]:
            this_qnorm = qnorm.loc[qnorm["enh_class"] == enh_class]
            if enh_class == "promoter":
                this_idx = df.index[np.logical_or(df["class"] == "tss", df["class"] == "promoter")]
            else:
                this_idx = df.index[np.logical_and(df["class"] != "tss", df["class"] != "promoter")]
            df.loc[this_idx, col + enh_class + ".quantile"] = df.loc[this_idx, col].rank() / len(
                this_idx
            )
            interpfunc = interp1d(
                this_qnorm["rank"], this_qnorm[col], kind="linear", fill_value="extrapolate"
            )
            df.loc[this_idx, col_dict[col]] = interpfunc(
                (1 - df.loc[this_idx, col + enh_class + ".quantile"]) * len(this_idx)
            ).clip(0)
    return df

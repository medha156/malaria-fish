"""X3: spatial organisation of parasite DNA (DAPI) and rRNA (FISH) in FISH-positive cells.

No training. FISH-positive, QC-passing cells of the 18 dev FOVs, labelled with the GMMs fitted
once on all 18 dev FOVs (repeat = fold = -1). Pixels: background-subtracted, measurement mask.
Cutoffs: the all-dev GMM p = 0.5 points (counts) applied to single pixels (intended).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .segment_qc import cell_windows, dapi_spot_peaks, local_masks


def cell_spatial(dapi: np.ndarray, fish: np.ndarray, meas: np.ndarray, dapi_cut: float, fish_cut: float,
                 sigma: float, min_distance: int) -> dict:
    """Pearson r (DAPI vs FISH), Manders M1/M2 and DAPI spot count for one cell."""
    d, f = dapi[meas].astype(np.float64), fish[meas].astype(np.float64)
    r = float(np.corrcoef(d, f)[0, 1]) if d.std() > 0 and f.std() > 0 else np.nan
    m1 = d[f > fish_cut].sum() / d.sum() if d.sum() > 0 else np.nan       # DAPI in FISH-positive pixels
    m2 = f[d > dapi_cut].sum() / f.sum() if f.sum() > 0 else np.nan       # FISH in DAPI-positive pixels
    peaks = dapi_spot_peaks(dapi, meas, sigma, min_distance)
    return {"pearson_r": r, "manders_m1": float(m1), "manders_m2": float(m2), "n_dapi_spots": int((peaks > dapi_cut).sum())}


def fov_spatial(arrays: dict, cells: pd.DataFrame, cfg: dict, dapi_cut: float, fish_cut: float) -> pd.DataFrame:
    """X3 table rows for the given cells of one FOV (cells: cell_id, cell_uid, fov_id)."""
    m, fc = cfg["measure"], cfg["features"]
    ids = dict(zip(cells.cell_id.astype(int), cells.cell_uid))
    rows = []
    for cid, (sy, sx) in cell_windows(arrays["labels"], m["dilation_px"] + 2):
        if cid not in ids:
            continue
        _, meas, _ = local_masks(arrays["labels"][sy, sx], cid, m["dilation_px"])
        r = cell_spatial(arrays["dapi"][sy, sx], arrays["fish"][sy, sx], meas, dapi_cut, fish_cut,
                         fc["spot_sigma"], fc["spot_min_distance"])
        rows.append({"cell_uid": ids[cid], "fov_id": cells.fov_id.iloc[0], **r})
    return pd.DataFrame(rows)


def summary(tab: pd.DataFrame) -> pd.DataFrame:
    """Median and IQR per metric, pooled and per FOV."""
    cols = ["pearson_r", "manders_m1", "manders_m2", "n_dapi_spots"]
    def agg(d, name):
        out = {"fov_id": name, "n_cells": len(d)}
        for c in cols:
            q = d[c].quantile([0.25, 0.5, 0.75])
            out.update({f"{c}_median": q[0.5], f"{c}_q1": q[0.25], f"{c}_q3": q[0.75]})
        return out
    return pd.DataFrame([agg(tab, "pooled")] + [agg(g, f) for f, g in tab.groupby("fov_id")])


def violin_figure(tab: pd.DataFrame):
    import matplotlib.pyplot as plt

    cols = ["pearson_r", "manders_m1", "manders_m2", "n_dapi_spots"]
    fovs = sorted(tab.fov_id.unique())
    fig, axes = plt.subplots(len(cols), 1, figsize=(max(6, 0.5 * len(fovs) + 2), 2.4 * len(cols)))
    for ax, c in zip(axes, cols):
        data = [tab[c].dropna().values] + [tab.loc[tab.fov_id == f, c].dropna().values for f in fovs]
        keep = [i for i, d in enumerate(data) if len(d) > 1]
        ax.violinplot([data[i] for i in keep], positions=keep, showmedians=True)
        ax.set_xticks(range(len(fovs) + 1), ["pooled"] + fovs, rotation=90, fontsize=7)
        ax.set_ylabel(c)
    fig.tight_layout()
    return fig

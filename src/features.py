"""Handcrafted per-cell features for B0-B6 (design doc: Feature baselines).

Masks: shape features come from the Cellpose mask; BF intensity/texture features use the
Cellpose mask (the dilation ring would add medium/membrane halo); DAPI features use the
measurement mask (2 px dilation, neighbours excluded), like dapi_score.
FISH never enters any feature (label leakage).

Two DAPI features depend on the fold's L2 cutoff (applied to pixels): DAPI-positive area and
the number of DAPI spots. They are returned in a separate long table keyed by fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from .segment_qc import cell_windows, dapi_spot_peaks, local_masks

SHAPE = ["area_um2", "circularity", "eccentricity", "solidity"]
GLCM_PROPS = ["contrast", "homogeneity", "energy", "correlation"]
DAPI_BASE = ["dapi_score", "integrated_dapi", "dapi_centroid_dist"]
DAPI_FOLD = ["dapi_pos_area_um2", "n_dapi_spots"]


def bf_feature_names(cfg: dict) -> list[str]:
    f = ["bf_mean", "bf_std", "bf_p5", "bf_p95", "bf_min", "bf_dark_area_um2", "bf_lapvar"]
    f += [f"glcm_{p}_d{d}" for d in cfg["features"]["glcm_distances"] for p in GLCM_PROPS]
    f += [f"lbp_{i}" for i in range(cfg["features"]["lbp_points"] + 2)]
    return f


def feature_sets(cfg: dict) -> dict[str, list[str]]:
    """Columns used by each baseline. B0 uses p_dapi directly (no features)."""
    bf = bf_feature_names(cfg)
    dapi = DAPI_BASE + DAPI_FOLD
    return {"B1": SHAPE + bf, "B2": SHAPE + bf, "B3": SHAPE + dapi, "B4": SHAPE + dapi,
            "B5": SHAPE + bf + dapi, "B6": SHAPE + bf + dapi}


def feature_groups(cfg: dict) -> dict[str, list[str]]:
    """Groups for permutation importance and coefficient charts."""
    bf = bf_feature_names(cfg)
    return {"shape": SHAPE,
            "bf_intensity": [c for c in bf if c.startswith("bf_") and c != "bf_lapvar"],
            "bf_texture": [c for c in bf if c.startswith(("glcm_", "lbp_"))] + ["bf_lapvar"],
            "dapi": DAPI_BASE + DAPI_FOLD}


def _glcm(win: np.ndarray, mask: np.ndarray, cfg: dict) -> dict:
    fc = cfg["features"]
    lo, hi = fc["glcm_range"]
    L = fc["glcm_levels"]
    q = np.clip(((win - lo) / (hi - lo) * (L - 1)).round(), 0, L - 1).astype(np.uint8) + 1
    q[~mask] = 0                                       # level 0 = outside the cell, dropped below
    out = {}
    for d in fc["glcm_distances"]:
        g = graycomatrix(q, [d], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=L + 1, symmetric=True)
        g = g[1:, 1:].astype(np.float64)
        s = g.sum(axis=(0, 1), keepdims=True)
        g = g / np.where(s == 0, 1, s)
        for p in GLCM_PROPS:
            out[f"glcm_{p}_d{d}"] = float(np.nanmean(graycoprops(g, p)))
    return out


def fov_features(arrays: dict, cells: pd.DataFrame, cfg: dict, dapi_cutoffs: dict[str, float]):
    """Features for the kept cells of one FOV.

    Inputs: preprocessed arrays; that FOV's rows of the cell table (cells_qc merged with scores,
    kept cells only); {fold_key: L2 pixel cutoff in counts} for every fold (keys like 'r0f1',
    'all' for the all-dev fit).
    Returns (base DataFrame one row per cell, fold DataFrame one row per cell x fold_key).
    """
    m, fc = cfg["measure"], cfg["features"]
    um2 = cfg["pixel_size_um"] ** 2
    labels = arrays["labels"]
    bf = arrays["bf"]
    by_id = cells.set_index("cell_id")
    own_all = np.isin(labels, by_id.index.values)
    dark_cut = float(np.percentile(bf[own_all], fc["dark_pct"]))
    keys = list(dapi_cutoffs)
    cut_arr = np.array([dapi_cutoffs[k] for k in keys])
    base, fold = [], []
    for cid, (sy, sx) in cell_windows(labels, m["dilation_px"] + 2):
        if cid not in by_id.index:
            continue
        c = by_id.loc[cid]
        own, meas, _ = local_masks(labels[sy, sx], cid, m["dilation_px"])
        b = bf[sy, sx]
        bv = b[own]
        r = {"cell_uid": c.cell_uid, "area_um2": c.area_um2, "circularity": c.circularity,
             "eccentricity": c.eccentricity, "solidity": c.solidity,
             "bf_mean": bv.mean(), "bf_std": bv.std(), "bf_p5": np.percentile(bv, 5),
             "bf_p95": np.percentile(bv, 95), "bf_min": bv.min(),
             "bf_dark_area_um2": (bv < dark_cut).sum() * um2, "bf_lapvar": c.lapvar}
        r.update(_glcm(b, own, cfg))
        lbp = local_binary_pattern(b.astype(np.float64), fc["lbp_points"], fc["lbp_radius"], "uniform")
        h = np.bincount(lbp[own].astype(int), minlength=fc["lbp_points"] + 2)[: fc["lbp_points"] + 2]
        r.update({f"lbp_{i}": v for i, v in enumerate(h / max(h.sum(), 1))})
        d = arrays["dapi"][sy, sx]
        dv = d[meas]
        r["dapi_score"], r["integrated_dapi"] = c.dapi_score, c.integrated_dapi
        yy, xx = np.nonzero(meas)
        w = dv.astype(np.float64)
        if w.sum() > 0:
            wy, wx = (yy * w).sum() / w.sum() + sy.start, (xx * w).sum() / w.sum() + sx.start
            radius = np.sqrt(c.area_px / np.pi)
            r["dapi_centroid_dist"] = float(np.hypot(wy - c.centroid_y, wx - c.centroid_x) / radius)
        else:
            r["dapi_centroid_dist"] = 0.0
        base.append(r)
        peaks = dapi_spot_peaks(d, meas, fc["spot_sigma"], fc["spot_min_distance"])
        pos_area = (dv[None, :] > cut_arr[:, None]).sum(1) * um2
        n_spots = (peaks[None, :] > cut_arr[:, None]).sum(1)
        for k, a, s in zip(keys, pos_area, n_spots):
            fold.append({"cell_uid": c.cell_uid, "fold_key": k, "dapi_pos_area_um2": float(a), "n_dapi_spots": int(s)})
    return pd.DataFrame(base), pd.DataFrame(fold)


def fold_key(repeat: int, fold: int) -> str:
    return "all" if repeat < 0 else f"r{repeat}f{fold}"


def design_matrix(base: pd.DataFrame, fold_feats: pd.DataFrame, key: str) -> pd.DataFrame:
    """Base features joined with one fold's cutoff-dependent DAPI features, indexed by cell_uid."""
    ff = fold_feats[fold_feats.fold_key == key].drop(columns="fold_key")
    return base.merge(ff, on="cell_uid", how="left").set_index("cell_uid")

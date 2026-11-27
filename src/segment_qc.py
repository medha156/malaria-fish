"""Segmentation QC, measurement masks and per-cell scores (design doc: Segmentation and QC; L1 step 2).

The provided Cellpose masks are accepted as they are. QC decides per cell whether to use it
(drop rules), how to measure it (measurement mask) and how to flag it.

Per-cell measurement mask: the cell mask dilated by `measure.dilation_px` (2 px), minus any
pixel that belongs to another cell's mask. It is used for fish_score, dapi_score, DAPI
features, the X3 analysis and the CNN crops.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import laplace, threshold_otsu
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries

SCORE_VARIANTS = {"p95": 95.0, "p99_5": 99.5, "max": 100.0}  # A6


def cell_windows(labels: np.ndarray, pad: int):
    """Yield (cell_id, (slice_y, slice_x)) with each cell's bbox padded by `pad` px (clipped)."""
    H, W = labels.shape
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, H)
        x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, W)
        yield i, (slice(y0, y1), slice(x0, x1))


def local_masks(lab_win: np.ndarray, cell_id: int, dilation_px: int):
    """Masks of one cell inside a window.

    Returns (own, meas, other): own = the cell's Cellpose mask; meas = own dilated by
    dilation_px with other cells' pixels removed; other = pixels of any other cell.
    """
    own = lab_win == cell_id
    other = (lab_win > 0) & ~own
    if dilation_px > 0:
        dil = ndi.distance_transform_edt(~own) <= dilation_px
    else:
        dil = own
    meas = dil & ~other
    return own, meas, other


# --------------------------------------------------------------------------------------
# Geometry and QC flags (notebook 01)
# --------------------------------------------------------------------------------------

def qc_dapi_threshold(dapi: np.ndarray, labels: np.ndarray) -> float:
    """QC DAPI pixel threshold: Otsu on background-subtracted DAPI pixels inside all masks.

    Used only for wbc_suspect and the extracellular-DNA count (no labels involved).
    """
    v = dapi[labels > 0]
    return float(threshold_otsu(v))


def cell_geometry_and_qc(arrays: dict, fov_id: str, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Region properties and per-FOV QC flags for every Cellpose cell of one FOV.

    Input: preprocessed arrays ('bf','dapi','fish','labels'), fov_id, config.
    Output: (table with one row per cell, FOV record with QC constants).
    Columns: fov_id, cell_id, cell_uid, area_px, area_um2, perimeter_px, circularity,
    eccentricity, solidity, centroid_y/x, bbox_*, edge, merged, small, dropped, drop_reason,
    kept, dapi_pos_area_qc_um2, dapi_pos_frac_qc, wbc_suspect, crenated, lapvar, clumped,
    n_neighbours.
    The `blurry` flag needs all FOVs; see flag_blurry.
    """
    q, m = cfg["qc"], cfg["measure"]
    labels = arrays["labels"]
    size = labels.shape[0]
    um2 = cfg["pixel_size_um"] ** 2
    thr = qc_dapi_threshold(arrays["dapi"], labels)
    lap = laplace(arrays["bf"].astype(np.float64))

    rows = []
    props = {p.label: p for p in regionprops(labels)}
    pad = max(m["dilation_px"], m["neighbour_touch_px"]) + 2
    for cid, (sy, sx) in cell_windows(labels, pad):
        p = props[cid]
        lab_w = labels[sy, sx]
        own, meas, other = local_masks(lab_w, cid, m["dilation_px"])
        near = ndi.distance_transform_edt(~own) <= m["neighbour_touch_px"]
        neigh_ids = np.unique(lab_w[near & other])
        dapi_pos = (arrays["dapi"][sy, sx] > thr) & meas
        r0, c0, r1, c1 = p.bbox
        perim = p.perimeter if p.perimeter > 0 else np.nan
        rows.append({
            "fov_id": fov_id, "cell_id": cid, "cell_uid": f"{fov_id}_{cid}",
            "area_px": int(p.area), "area_um2": p.area * um2, "perimeter_px": p.perimeter,
            "circularity": 4 * np.pi * p.area / perim ** 2, "eccentricity": p.eccentricity,
            "solidity": p.solidity, "centroid_y": p.centroid[0], "centroid_x": p.centroid[1],
            "bbox_r0": r0, "bbox_c0": c0, "bbox_r1": r1, "bbox_c1": c1,
            "edge": bool(r0 <= q["edge_px"] or c0 <= q["edge_px"] or r1 >= size - q["edge_px"] or c1 >= size - q["edge_px"]),
            "dapi_pos_area_qc_um2": dapi_pos.sum() * um2,
            "dapi_pos_frac_qc": dapi_pos.sum() / max(own.sum(), 1),
            "lapvar": float(lap[sy, sx][own].var()),
            "n_neighbours": int(len(neigh_ids)), "clumped": bool(len(neigh_ids) > 0),
        })
    df = pd.DataFrame(rows)
    med = float(df.loc[~df.edge, "area_px"].median())
    df["area_rel"] = df.area_px / med
    df["small"] = df.area_rel < q["area_min_frac"]
    df["merged"] = (df.area_rel > q["area_max_frac"]) | (
        (df.solidity < q["merge_solidity"]) & (df.area_rel > q["merge_area_frac"]))
    reasons = []
    for e, mg, s in zip(df.edge, df.merged, df.small):
        reasons.append("edge" if e else "merged" if mg else "small" if s else "")
    df["drop_reason"] = reasons
    df["dropped"] = df.drop_reason != ""
    df["kept"] = ~df.dropped
    df["wbc_suspect"] = df.kept & ((df.dapi_pos_area_qc_um2 > q["wbc_dapi_area_um2"]) |
                                   (df.dapi_pos_frac_qc > q["wbc_dapi_frac"]))
    df["crenated"] = df.kept & (df.solidity < q["crenated_solidity"]) & (df.area_rel <= q["merge_area_frac"])
    rec = {"fov_id": fov_id, "median_area_px": med, "qc_dapi_threshold": thr}
    rec.update(extracellular_dna(arrays["dapi"], labels, thr, q["extracellular_outside_frac"]))
    return df, rec


def flag_blurry(lapvar: pd.Series, kept: pd.Series, pct: float) -> tuple[pd.Series, float]:
    """`blurry` = BF Laplacian variance in the lowest `pct` % of all kept cells (all FOVs).

    Label-free by construction: it receives only BF-derived values (see Leakage audit).
    Returns (boolean Series, cutoff).
    """
    cut = float(np.percentile(lapvar[kept], pct))
    return (lapvar < cut) & kept, cut


def extracellular_dna(dapi: np.ndarray, labels: np.ndarray, thr: float, outside_frac: float) -> dict:
    """Count bright DAPI components with >= outside_frac of their area outside every mask."""
    bright = dapi > thr
    comp, n = ndi.label(bright)
    if n == 0:
        return {"extracell_dna_components": 0, "extracell_dna_px": 0,
                "bright_dapi_px_outside": 0, "bright_dapi_px_inside": 0}
    inside = labels > 0
    tot = np.bincount(comp.ravel(), minlength=n + 1)[1:]
    out = np.bincount(comp.ravel(), weights=(~inside).ravel(), minlength=n + 1)[1:]
    ext = (out / np.maximum(tot, 1)) >= outside_frac
    return {"extracell_dna_components": int(ext.sum()), "extracell_dna_px": int(tot[ext].sum()),
            "bright_dapi_px_outside": int((bright & ~inside).sum()),
            "bright_dapi_px_inside": int((bright & inside).sum())}


# --------------------------------------------------------------------------------------
# Scores, rim fraction, bleed (notebook 02)
# --------------------------------------------------------------------------------------

def tophat_background(img: np.ndarray, radius_px: int) -> np.ndarray:
    """A7: local background removal by white top-hat (grey opening with a square of side 2r+1)."""
    size = 2 * radius_px + 1
    return (img - ndi.grey_opening(img, size=(size, size))).astype(np.float32)


def cell_scores(arrays: dict, cells: pd.DataFrame, cfg: dict, fish_tophat: np.ndarray | None = None) -> pd.DataFrame:
    """fish_score, dapi_score, rim_fraction, score variants and bleed_suspect for kept cells.

    Input: preprocessed arrays of one FOV; that FOV's rows of cells_qc (kept cells are scored).
    Output columns: cell_uid, fish_score, dapi_score, fish_score_<variant> (A6),
    fish_score_tophat (A7, if given), integrated_dapi, rim_fraction, rim_audit,
    peak_y/peak_x (brightest FISH pixel), bleed_neighbour, bleed_suspect.
    Scores are the `score_percentile` (99th) percentile inside the measurement mask.
    """
    m = cfg["measure"]
    labels = arrays["labels"]
    kept_ids = set(cells.loc[cells.kept, "cell_id"].astype(int))
    pad = m["dilation_px"] + m["bleed_dist_px"] + 2
    rows = []
    for cid, (sy, sx) in cell_windows(labels, pad):
        if cid not in kept_ids:
            continue
        lab_w = labels[sy, sx]
        own, meas, other = local_masks(lab_w, cid, m["dilation_px"])
        f = arrays["fish"][sy, sx]
        d = arrays["dapi"][sy, sx]
        fv, dv = f[meas], d[meas]
        fs = float(np.percentile(fv, m["score_percentile"]))
        r = {"cell_uid": cells.fov_id.iloc[0] + f"_{cid}", "fish_score": fs,
             "dapi_score": float(np.percentile(dv, m["score_percentile"])),
             "integrated_dapi": float(dv.sum()), "meas_area_px": int(meas.sum())}
        for name, pct in SCORE_VARIANTS.items():
            r[f"fish_score_{name}"] = float(np.percentile(fv, pct))
        if fish_tophat is not None:
            r["fish_score_tophat"] = float(np.percentile(fish_tophat[sy, sx][meas], m["score_percentile"]))
        bright = meas & (f >= fs)
        ring = meas & ~own
        r["rim_fraction"] = float((bright & ring).sum() / max(bright.sum(), 1))
        # brightest FISH pixel and its nearest other mask
        fm = np.where(meas, f, -np.inf)
        py, px = np.unravel_index(np.argmax(fm), fm.shape)
        r["peak_y"], r["peak_x"] = int(py + sy.start), int(px + sx.start)
        if other.any():
            dist, (iy, ix) = ndi.distance_transform_edt(~other, return_indices=True)
            r["peak_dist_other"] = float(dist[py, px])
            r["bleed_neighbour"] = int(lab_w[iy[py, px], ix[py, px]])
        else:
            r["peak_dist_other"] = np.inf
            r["bleed_neighbour"] = 0
        rows.append(r)
    df = pd.DataFrame(rows)
    df["rim_audit"] = df.rim_fraction > m["rim_audit_cutoff"]
    # bleed rule needs every neighbour's score; neighbours that were dropped are scored too
    neigh_score = _neighbour_scores(arrays, labels, df, cells, cfg)
    df["neighbour_fish_score"] = neigh_score
    df["bleed_suspect"] = (df.peak_dist_other <= m["bleed_dist_px"]) & \
                          (df.neighbour_fish_score >= m["bleed_ratio"] * df.fish_score)
    return df


def _neighbour_scores(arrays, labels, df, cells, cfg) -> np.ndarray:
    """fish_score of each cell's bleed neighbour (computed on demand for dropped neighbours)."""
    m = cfg["measure"]
    known = {int(u.rsplit("_", 1)[1]): s for u, s in zip(df.cell_uid, df.fish_score)}
    out = []
    wins = None
    for nb in df.bleed_neighbour.astype(int):
        if nb == 0:
            out.append(np.nan)
            continue
        if nb not in known:
            if wins is None:
                wins = dict(cell_windows(labels, m["dilation_px"] + 2))
            sy, sx = wins[nb]
            _, meas, _ = local_masks(labels[sy, sx], nb, m["dilation_px"])
            known[nb] = float(np.percentile(arrays["fish"][sy, sx][meas], m["score_percentile"]))
        out.append(known[nb])
    return np.asarray(out, float)


def dapi_spot_peaks(dapi_win: np.ndarray, meas: np.ndarray, sigma: float, min_distance: int) -> np.ndarray:
    """Heights of local maxima of the Gaussian-smoothed DAPI inside `meas` (>= min_distance apart).

    The spot count above a cutoff c is (heights > c).sum(); storing heights lets every fold
    use its own L2 cutoff without recomputing.
    """
    sm = ndi.gaussian_filter(dapi_win.astype(np.float32), sigma)
    pk = peak_local_max(sm, min_distance=min_distance, labels=meas.astype(np.uint8), exclude_border=False)
    if len(pk) == 0:
        return np.zeros(0, np.float32)
    return sm[pk[:, 0], pk[:, 1]].astype(np.float32)


# --------------------------------------------------------------------------------------
# Spot-check grids
# --------------------------------------------------------------------------------------

def _crop(img, cy, cx, size, fill):
    h = size // 2
    out = np.full((size, size), fill, img.dtype)
    y0, x0 = int(round(cy)) - h, int(round(cx)) - h
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + size, img.shape[0]), min(x0 + size, img.shape[1])
    out[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
    return out


def spotcheck_figure(arrays: dict, cells: pd.DataFrame, fov_id: str, n_random: int, seed: int = 0,
                     tile: int = 96):
    """PNG grid for the manual spot check: n_random random kept cells plus every flagged cell.

    Each cell shows BF with its outline (yellow), DAPI and FISH. Returns a matplotlib figure.
    """
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    flag_cols = ["dropped", "wbc_suspect", "crenated", "blurry"]
    flag_cols = [c for c in flag_cols if c in cells]
    flagged = cells[cells[flag_cols].any(axis=1)]
    kept = cells[cells.kept & ~cells.index.isin(flagged.index)]
    rand = kept.sample(min(n_random, len(kept)), random_state=int(rng.integers(1 << 31)))
    show = pd.concat([rand, flagged])
    labels = arrays["labels"]
    lim = {k: np.percentile(arrays[k][labels > 0], [0.5, 99.9]) for k in ("bf", "dapi", "fish")}
    per_row = 6
    nrow = int(np.ceil(len(show) / per_row))
    fig, axes = plt.subplots(max(nrow, 1), per_row * 3, figsize=(per_row * 3 * 1.1, max(nrow, 1) * 1.25))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (_, c) in enumerate(show.iterrows()):
        r, col = divmod(i, per_row)
        lab = _crop(labels, c.centroid_y, c.centroid_x, tile, 0)
        edge = find_boundaries(lab == c.cell_id)
        tags = [f for f in flag_cols if c[f]]
        if c.get("drop_reason"):
            tags = [c.drop_reason] + [t for t in tags if t != "dropped"]
        for j, k in enumerate(("bf", "dapi", "fish")):
            ax = axes[r, col * 3 + j]
            im = _crop(arrays[k], c.centroid_y, c.centroid_x, tile, np.nan)
            lo, hi = lim[k]
            im = np.clip((im - lo) / (hi - lo + 1e-9), 0, 1)
            if k == "bf":
                rgb = np.dstack([im] * 3)
                rgb[edge] = [1, 1, 0]
                ax.imshow(rgb)
                ax.set_title(f"{c.cell_id} {','.join(tags)}"[:22], fontsize=5)
            else:
                ax.imshow(im, cmap="Blues_r" if k == "dapi" else "Reds_r", vmin=0, vmax=1)
    fig.suptitle(f"{fov_id}: {len(rand)} random kept + {len(flagged)} flagged (BF | DAPI | FISH)", fontsize=8)
    fig.tight_layout()
    return fig

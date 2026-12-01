"""X1: Grad-CAM localisation (and A9: Integrated Gradients) against the FISH-marked parasite.

Per cell: heat map (96 x 96, 0-1, zeroed outside the cell's measurement mask);
hit = hottest pixel inside the parasite region dilated by `tol` px;
energy_ratio = (share of map inside region) / (share of cell area the region covers);
baseline_hit / baseline_energy = the same averaged over random placements of the region in the cell.
Parasite region = cell pixels whose background-subtracted FISH exceeds the fold's FISH GMM cutoff
(cell-level p = 0.5 point applied to pixels; intended).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi


class _Logit:
    """Grad-CAM target: the single positive-class logit."""

    def __call__(self, out):
        return out if out.ndim == 0 else out[..., 0]


def gradcam_maps(model, x: np.ndarray, batch: int = 64) -> np.ndarray:
    """Grad-CAM on model.net.layer4[-1] for normalised crops x (N, C, H, W). Returns (N, H, W) in 0-1."""
    from pytorch_grad_cam import GradCAM

    device = next(model.parameters()).device
    maps = []
    with GradCAM(model=model, target_layers=[model.net.layer4[-1]]) as cam:
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).to(device)
            maps.append(cam(input_tensor=xb, targets=[_Logit()] * len(xb)))
    return np.concatenate(maps).astype(np.float32)


def ig_maps(model, x: np.ndarray, batch: int = 32, steps: int = 32) -> np.ndarray:
    """A9: Integrated Gradients (captum), baseline = zeros (the training mean after z-scoring);
    |attribution| summed over channels, scaled to 0-1 per cell."""
    from captum.attr import IntegratedGradients

    device = next(model.parameters()).device
    ig = IntegratedGradients(model)
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(x[i:i + batch]).to(device).requires_grad_()
        a = ig.attribute(xb, baselines=torch.zeros_like(xb), n_steps=steps, internal_batch_size=batch)
        a = a.abs().sum(1).detach().cpu().numpy()
        out.append(a / (a.reshape(len(a), -1).max(1)[:, None, None] + 1e-12))
    return np.concatenate(out).astype(np.float32)


def _score(m: np.ndarray, region: np.ndarray, cell: np.ndarray, tol: int) -> tuple[float, float]:
    reg_tol = ndi.binary_dilation(region, iterations=tol) if tol > 0 else region
    hot = np.unravel_index(np.argmax(m), m.shape)
    hit = float(reg_tol[hot])
    tot = m[cell].sum()
    share_map = m[region].sum() / tot if tot > 0 else np.nan
    share_area = region.sum() / cell.sum()
    return hit, float(share_map / share_area) if share_area > 0 else np.nan


def localisation(maps: np.ndarray, cell_masks: np.ndarray, fish: np.ndarray, cutoff: float, tol: int = 2,
                 n_random: int = 100, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Score maps against parasite regions. Returns (per-cell table, masked maps).

    maps: (N, H, W) raw maps; cell_masks: (N, H, W) bool measurement masks; fish: (N, H, W) raw
    background-subtracted FISH crops; cutoff: FISH cutoff in raw counts, a scalar or one value
    per cell (the fold's cutoff / the cell's FOV fish_norm_factor).
    """
    rng = np.random.default_rng(seed)
    cuts = np.broadcast_to(np.asarray(cutoff, float), (len(maps),))
    rows, out = [], np.zeros_like(maps)
    for i in range(len(maps)):
        cell = cell_masks[i].astype(bool)
        m = np.where(cell, maps[i], 0)
        if m.max() > 0:
            m = m / m.max()
        out[i] = m
        region = (fish[i] > cuts[i]) & cell
        r = {"region_px": int(region.sum()), "cell_px": int(cell.sum())}
        if region.sum() == 0:
            rows.append({**r, "hit": np.nan, "energy_ratio": np.nan, "baseline_hit": np.nan, "baseline_energy": np.nan})
            continue
        r["hit"], r["energy_ratio"] = _score(m, region, cell, tol)
        ry, rx = np.nonzero(region)
        cy, cx = ry.mean(), rx.mean()
        cyy, cxx = np.nonzero(cell)
        bh, be = [], []
        for _ in range(n_random):
            j = rng.integers(len(cyy))
            dy, dx = int(round(cyy[j] - cy)), int(round(cxx[j] - cx))
            yy, xx = ry + dy, rx + dx
            ok = (yy >= 0) & (yy < cell.shape[0]) & (xx >= 0) & (xx < cell.shape[1])
            reg = np.zeros_like(cell)
            reg[yy[ok], xx[ok]] = True
            reg &= cell
            if reg.sum() == 0:
                continue
            h, e = _score(m, reg, cell, tol)
            bh.append(h)
            be.append(e)
        r["baseline_hit"], r["baseline_energy"] = float(np.mean(bh)), float(np.nanmean(be))
        rows.append(r)
    return pd.DataFrame(rows), out.astype(np.float16)


def summary_table(per_cell: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Hit rate and median energy ratio vs baseline per model (and subset), FOV cluster-bootstrap CI."""
    rng = np.random.default_rng(seed)
    rows = []
    for (model, subset), g in per_cell.dropna(subset=["hit"]).groupby(["model", "subset"]):
        fovs = g.fov_id.unique()
        by = {f: g[g.fov_id == f] for f in fovs}

        def stats(d):
            return np.array([d.hit.mean(), d.energy_ratio.median(), d.baseline_hit.mean(), d.baseline_energy.median()])

        point = stats(g)
        boots = np.array([stats(pd.concat([by[f] for f in rng.choice(fovs, len(fovs))])) for _ in range(n_boot)])
        lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
        rows.append({"model": model, "subset": subset, "n_cells": len(g),
                     "hit_rate": point[0], "hit_lo": lo[0], "hit_hi": hi[0],
                     "energy_median": point[1], "energy_lo": lo[1], "energy_hi": hi[1],
                     "baseline_hit": point[2], "baseline_hit_lo": lo[2], "baseline_hit_hi": hi[2],
                     "baseline_energy": point[3]})
    return pd.DataFrame(rows)


def example_figure(bf: np.ndarray, maps: np.ndarray, regions: np.ndarray, titles: list[str]):
    """12-cell figure: BF, map overlay, parasite outline (include failures in the selection)."""
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    n = len(bf)
    fig, axes = plt.subplots(n, 2, figsize=(4, 2 * n), squeeze=False)
    for i in range(n):
        axes[i, 0].imshow(bf[i], cmap="gray")
        axes[i, 1].imshow(bf[i], cmap="gray")
        axes[i, 1].imshow(maps[i], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        e = find_boundaries(regions[i])
        axes[i, 1].contour(e, levels=[0.5], colors="w", linewidths=0.8)
        axes[i, 0].set_title(titles[i], fontsize=6, loc="left")
        for a in axes[i]:
            a.axis("off")
    fig.tight_layout()
    return fig

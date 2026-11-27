"""Preprocessing (design doc: Preprocessing steps 1-4).

All functions work on raw uint16 images cast to float32. Every constant used per FOV is
returned in a record dict so it can be logged.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation


def dilate_union(labels: np.ndarray, px: int) -> np.ndarray:
    """Boolean mask of all cells (labels > 0) dilated by `px` pixels (Euclidean disk)."""
    m = labels > 0
    if px <= 0:
        return m
    # distance from every background pixel to the nearest cell pixel
    d = ndi.distance_transform_edt(~m)
    return d <= px


def background_median(img: np.ndarray, labels: np.ndarray, dilation_px: int) -> float:
    """Median of pixels outside every Cellpose mask dilated by `dilation_px` (one FOV, one channel)."""
    outside = ~dilate_union(labels, dilation_px)
    if outside.sum() < 1000:
        raise ValueError(f"Only {outside.sum()} background pixels; cannot estimate background.")
    return float(np.median(img[outside]))


def _standardise(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    return ((x - x.mean()) / (x.std() + 1e-12)).astype(np.float32)


def estimate_shift(ref: np.ndarray, mov: np.ndarray, upsample: int = 10) -> np.ndarray:
    """Sub-pixel (dy, dx) shift that registers `mov` onto `ref` (phase cross-correlation).

    Both images are standardised first (avoids overflow with uint16-range values).
    Apply the result with apply_shift(mov, shift).
    """
    shift, _, _ = phase_cross_correlation(_standardise(ref), _standardise(mov),
                                          upsample_factor=upsample, normalization=None)
    return np.asarray(shift, float)


def estimate_bf_fluor_shift(labels: np.ndarray, fish: np.ndarray, upsample: int = 10) -> np.ndarray:
    """BF <-> fluorescence offset, estimated as Cellpose mask vs FISH autofluorescence.

    Every RBC glows faintly in FISH, so whole-cell shapes are shared by the mask (drawn on BF)
    and the FISH image. FISH is clipped at its 99th percentile so parasite spots do not
    dominate. LOG ONLY: this estimate is never applied (user decision, Nov 2026), because on
    real data it is fuzzy (several px between methods with almost no gain in match quality)
    while overlays look aligned by eye. The doc's original method (DAPI vs inverted BF inside
    masks) was rejected: DAPI is empty in uninfected cells, so it returned 11 and 181 px.
    """
    f = np.clip(fish, None, np.percentile(fish, 99))
    return estimate_shift((labels > 0).astype(np.float32), f, upsample)


def apply_shift(img: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Sub-pixel shift with scipy.ndimage.shift (order 1, edge pixels repeated)."""
    return ndi.shift(img, shift, order=1, mode="nearest").astype(np.float32)


def preprocess_fov(raw: dict[str, np.ndarray], cfg: dict) -> tuple[dict[str, np.ndarray], dict]:
    """Registration check, background subtraction (DAPI, FISH) and BF normalisation for one FOV.

    Input: raw = {'dapi','fish','bf': float32 raw counts, 'labels': int32}.
    Output: (arrays, record)
      arrays: 'dapi','fish' = background-subtracted counts clipped at 0 (float32);
              'bf' = BF / background median (medium = 1.0, cells < 1); 'labels' unchanged.
      record: shifts (px), whether applied, background values, BF background.
    Registration: both estimates are LOGGED ONLY, never applied (user decisions, Nov 2026).
    - DAPI <-> FISH (phase correlation): unreliable, because parasite DNA and rRNA are adjacent,
      not identical, structures. On real FOVs the four quadrants of one FOV disagreed by up to
      11 px, planted shifts were recovered up to 4 px off, and one FOV returned 519 px.
      Applying it moved FISH away from the masks and would bias X3 toward overlap. FOVs above
      cfg['preprocess']['fish_shift_review_px'] get shift_fish_review = True (by-eye check).
    - BF <-> fluorescence (mask vs FISH autofluorescence): see estimate_bf_fluor_shift. BF and
      the masks are aligned by construction (Cellpose ran on BF).
    """
    pp = cfg["preprocess"]
    labels = raw["labels"]
    rec: dict = {}

    s = estimate_shift(raw["dapi"], raw["fish"], pp["registration_upsample"])
    mag = float(np.hypot(*s))
    rec.update({"shift_fish_dy": float(s[0]), "shift_fish_dx": float(s[1]), "shift_fish_px": mag,
                "shift_fish_applied": False, "shift_fish_review": bool(mag > pp["fish_shift_review_px"])})
    out = {"dapi": raw["dapi"].astype(np.float32), "labels": labels, "bf": raw["bf"].astype(np.float32),
           "fish": raw["fish"].astype(np.float32)}                      # never shifted
    sb = estimate_bf_fluor_shift(labels, out["fish"], pp["registration_upsample"])
    rec.update({"shift_bf_fluor_dy": float(sb[0]), "shift_bf_fluor_dx": float(sb[1]),
                "shift_bf_fluor_px": float(np.hypot(*sb)), "shift_bf_fluor_applied": False})

    for key in ("dapi", "fish"):
        bg = background_median(out[key], labels, pp["bg_mask_dilation_px"])
        rec[f"bg_{key}"] = bg
        out[key] = np.clip(out[key] - bg, 0, None).astype(np.float32)
    bg_bf = background_median(out["bf"], labels, pp["bg_mask_dilation_px"])
    rec["bg_bf"] = bg_bf
    out["bf"] = (out["bf"] / bg_bf).astype(np.float32)
    return out, rec


def registration_figure(arrays: dict, fov_id: str, size: int = 300, n_regions: int = 3, seed: int = 0):
    """By-eye registration check: BF (grey) with DAPI (blue), FISH (red) and mask outlines (yellow)
    in `n_regions` regions centred on the brightest-DAPI cells. Spots should sit inside outlines."""
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries

    lab = arrays["labels"]
    edge = find_boundaries(lab)
    sm = ndi.maximum_filter(np.where(lab > 0, arrays["dapi"], 0), size=31)
    order = np.argsort(sm.ravel())[::-1]
    centres = []
    for i in order:
        y, x = divmod(int(i), sm.shape[1])
        if all(abs(y - a) > size or abs(x - b) > size for a, b in centres):
            centres.append((y, x))
        if len(centres) == n_regions:
            break

    def nrm(a, lo, hi):
        l, h = np.percentile(a, [lo, hi])
        return np.clip((a - l) / (h - l + 1e-9), 0, 1)

    fig, axes = plt.subplots(1, len(centres), figsize=(5 * len(centres), 5), squeeze=False)
    H = lab.shape[0]
    for ax, (y, x) in zip(axes[0], centres):
        y0, x0 = int(np.clip(y - size // 2, 0, H - size)), int(np.clip(x - size // 2, 0, H - size))
        sl = (slice(y0, y0 + size), slice(x0, x0 + size))
        rgb = np.dstack([nrm(arrays["bf"][sl], 0.5, 99.5) * 0.6] * 3)
        rgb[..., 2] = np.maximum(rgb[..., 2], nrm(arrays["dapi"][sl], 50, 99.9))
        rgb[..., 0] = np.maximum(rgb[..., 0], nrm(arrays["fish"][sl], 50, 99.9))
        rgb[edge[sl]] = [1, 1, 0]
        ax.imshow(rgb)
        ax.set_title(f"{fov_id} y={y0} x={x0}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Registration by eye: BF grey, DAPI blue, FISH red, masks yellow; spots must sit inside outlines")
    fig.tight_layout()
    return fig


def background_stability(img: np.ndarray, labels: np.ndarray, dilations=(5, 10, 15, 20)) -> dict:
    """Background median at several mask dilations (Open parameter check: stable at 5-20 px)."""
    return {int(d): background_median(img, labels, d) for d in dilations}

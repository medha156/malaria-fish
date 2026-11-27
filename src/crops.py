"""96 px single-cell crops for the CNNs (design doc: CNNs, Input sizing).

Crops are centred on the mask centroid at native resolution (never resized). Pixels outside
the cell's measurement mask (2 px dilation, neighbours excluded) are set to background:
1.0 for BF, 0 for fluorescence. Crops are fold-independent; per-fold z-scoring happens at
training time (cnn.py). Stored per FOV as float16 npz with channels:
    bf (masked), bf_raw (unmasked, A3), dapi, fish (masked), meas (measurement mask 0/1),
    own (Cellpose mask 0/1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .segment_qc import local_masks

BG = {"bf": 1.0, "bf_raw": 1.0, "dapi": 0.0, "fish": 0.0, "meas": 0.0, "own": 0.0}
CHANNELS = ["bf", "bf_raw", "dapi", "fish", "meas", "own"]


def _window(img, cy, cx, size, fill):
    h = size // 2
    out = np.full((size, size), fill, dtype=np.float32)
    y0, x0 = int(round(cy)) - h, int(round(cx)) - h
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + size, img.shape[0]), min(x0 + size, img.shape[1])
    if ye > ys and xe > xs:
        out[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
    return out


def fov_crops(arrays: dict, cells: pd.DataFrame, cfg: dict, size: int | None = None) -> dict[str, np.ndarray]:
    """Crops for every row of `cells` (kept cells of one FOV; needs cell_id, cell_uid, centroid_y/x).

    Returns {'cell_uid': (N,) str, '<channel>': (N, size, size) float16 for each channel}.
    """
    size = size or cfg["crops"]["size"]
    d = cfg["measure"]["dilation_px"]
    labels = arrays["labels"]
    out = {c: [] for c in CHANNELS}
    for _, c in cells.iterrows():
        lab = _window(labels, c.centroid_y, c.centroid_x, size, 0).astype(np.int32)
        own, meas, _ = local_masks(lab, int(c.cell_id), d)
        bf = _window(arrays["bf"], c.centroid_y, c.centroid_x, size, 1.0)
        out["bf_raw"].append(bf)
        out["bf"].append(np.where(meas, bf, BG["bf"]))
        for k in ("dapi", "fish"):
            out[k].append(np.where(meas, _window(arrays[k], c.centroid_y, c.centroid_x, size, 0.0), 0.0))
        out["meas"].append(meas.astype(np.float32))
        out["own"].append(own.astype(np.float32))
    res = {k: np.asarray(v, np.float16) if v else np.zeros((0, size, size), np.float16) for k, v in out.items()}
    res["cell_uid"] = np.asarray(cells.cell_uid.tolist(), dtype=str)   # fixed-width unicode, loads without pickle
    return res


class CropStore:
    """All crops in memory, indexed by cell_uid. Images as float32 arrays (N, size, size) per channel."""

    def __init__(self, npz_paths):
        parts = [dict(np.load(p, allow_pickle=False)) for p in npz_paths]
        self.uids = np.concatenate([p["cell_uid"] for p in parts])
        self.ch = {c: np.concatenate([p[c] for p in parts]) for c in CHANNELS}   # float16 in memory
        self.index = {u: i for i, u in enumerate(self.uids)}

    def idx(self, uids) -> np.ndarray:
        return np.array([self.index[u] for u in uids], dtype=np.int64)

    def stack(self, uids, channels) -> np.ndarray:
        """(N, C, size, size) float32 for the given cells and channels."""
        i = self.idx(uids)
        return np.stack([self.ch[c][i] for c in channels], axis=1).astype(np.float32)

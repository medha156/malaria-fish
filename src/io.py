"""Load fields of view (FOVs) of the Prakash lab FISH/DAPI data.
Layout: DATA_PATH/20261111_Pfal_FISH_r3c7/20261111_Pfal_FISH_r3c7_<suffix>.tif
"""
from pathlib import Path
import re
import numpy as np
import tifffile

FILES = {
    "dapi":   "decon_Export_Dapi Admin.tif",
    "fish":   "decon_Export_TRITC KSLY.tif",
    "bf":     "Export_transmitted_flatfield.tif",
    "labels": "cellpose_labels.tif",
}


def _norm(x, pct=99.9):
    """Per-image normalization (exports look autoscaled per image)."""
    x = x.astype(np.float32)
    return x / np.percentile(x, pct)


def list_fovs(data_path):
    """Return {fov_id: folder} for every folder whose name ends in _r#c#."""
    out = {}
    for d in Path(data_path).iterdir():
        m = re.search(r"_(r\d+c\d+)$", d.name)
        if d.is_dir() and m:
            out[m.group(1)] = d
    return dict(sorted(out.items()))


def check_fovs(data_path):
    """Print which FOVs have all four required files."""
    for fov, d in list_fovs(data_path).items():
        missing = [k for k, suf in FILES.items() if not (d / f"{d.name}_{suf}").exists()]
        print(fov, "OK" if not missing else f"missing: {missing}")


def load_fov(data_path, fov, normalize=True):
    """Return dict with 'dapi', 'fish', 'bf' (float32) and 'labels' for one FOV."""
    d = list_fovs(data_path)[fov]
    out = {k: tifffile.imread(d / f"{d.name}_{suf}") for k, suf in FILES.items()}
    if normalize:
        for k in ("dapi", "fish", "bf"):
            out[k] = _norm(out[k])
    return out

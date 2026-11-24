"""Load one field of view (FOV) of the Prakash lab FISH/DAPI data."""
from pathlib import Path
import numpy as np
import tifffile

PREFIX = "20261111_Pfal_FISH_"


def _norm(x, pct=99.9):
    """Per-image normalization (exports look autoscaled per image)."""
    x = x.astype(np.float32)
    return x / np.percentile(x, pct)


def load_fov(data_path, fov="r3c7", normalize=True):
    """Return dict with 'dapi', 'fish', 'bf' (float32) and 'labels' (int) for one FOV."""
    p = Path(data_path)
    base = f"{PREFIX}{fov}_"
    dapi = tifffile.imread(p / f"{base}decon_Export_Dapi Admin.tif")
    fish = tifffile.imread(p / f"{base}decon_Export_TRITC KSLY.tif")
    bf = tifffile.imread(p / f"{base}Export_transmitted_flatfield.tif")
    labels = tifffile.imread(p / f"{base}cellpose_labels.tif")
    if normalize:
        dapi, fish, bf = _norm(dapi), _norm(fish), _norm(bf)
    return {"dapi": dapi, "fish": fish, "bf": bf, "labels": labels}


def list_fovs(data_path):
    """Find all FOV ids (e.g. 'r3c7') that have a cellpose_labels file."""
    return sorted(
        f.name[len(PREFIX):].split("_")[0]
        for f in Path(data_path).glob(f"{PREFIX}*_cellpose_labels.tif")
        if not f.name.startswith("._")
    )

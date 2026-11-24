"""Load fields of view (FOVs) of the Prakash lab FISH/DAPI data.
Layout: DATA_PATH/<PREFIX><fov_id>/ contains files ending in the suffixes below.
File names inside a folder may use a different id than the folder (e.g. r1c1/ holds *_013_*).
"""
from pathlib import Path
import numpy as np
import tifffile

PREFIX = "20261111_Pfal_FISH_"

SUFFIXES = {
    "dapi":   "_decon_Export_Dapi Admin.tif",
    "fish":   "_decon_Export_TRITC KSLY.tif",
    "bf":     "_Export_transmitted_flatfield.tif",
    "labels": "_cellpose_labels.tif",
}


def _norm(x, pct=99.9):
    """Per-image normalization (exports look autoscaled per image)."""
    x = x.astype(np.float32)
    return x / np.percentile(x, pct)


def list_fovs(data_path, prefix=PREFIX):
    """Return {fov_id: folder} for every folder starting with prefix.
    fov_id is whatever follows the prefix (e.g. 'r3c7', '006')."""
    return {d.name[len(prefix):]: d
            for d in sorted(Path(data_path).iterdir())
            if d.is_dir() and d.name.startswith(prefix)}


def find_files(folder):
    """Return {key: path} by matching file-name endings; None if not found."""
    files = [f for f in Path(folder).glob("*.tif") if not f.name.startswith("._")]
    out = {}
    for key, suf in SUFFIXES.items():
        hits = [f for f in files if f.name.endswith(suf)]
        if len(hits) > 1:
            print(f"WARNING {folder.name}: {len(hits)} files end with '{suf}', using {hits[0].name}")
        out[key] = hits[0] if hits else None
    return out


def check_fovs(data_path):
    """Print which FOVs have all four required files, and the id used in the file names."""
    for fov, d in list_fovs(data_path).items():
        f = find_files(d)
        missing = [k for k, p in f.items() if p is None]
        found = next((p for p in f.values() if p is not None), None)
        file_id = found.name[len(PREFIX):].split("_")[0] if found else "-"
        note = "" if file_id == fov else f"  (files named '{file_id}')"
        print(f"{fov:8s}", "OK" if not missing else f"missing: {missing}", note)


def load_fov(data_path, fov, normalize=True):
    """Return dict with 'dapi', 'fish', 'bf' (float32) and 'labels' for one FOV."""
    f = find_files(list_fovs(data_path)[fov])
    missing = [k for k, p in f.items() if p is None]
    if missing:
        raise FileNotFoundError(f"{fov}: missing {missing}")
    out = {k: tifffile.imread(p) for k, p in f.items()}
    if normalize:
        for k in ("dapi", "fish", "bf"):
            out[k] = _norm(out[k])
    return out

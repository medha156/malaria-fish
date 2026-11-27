"""Find and load fields of view (FOVs) of the Prakash lab FISH/DAPI data.

Layout: DATA_PATH/<PREFIX><fov_id>/ holds the files of one FOV.
The FOV id comes from the folder name only. File names are matched by their channel
suffix; the token before the suffix carries no meaning (it is 'r3c5' in some folders and
'010' in others) and is not checked.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

PREFIX = "20261111_Pfal_FISH_"

# key -> channel part of the file name ("rest"); matched as _<rest>.tif with optional
# whitespace before .tif. Raw "Export_transmitted .tif", "decon_Export.tif", overlays,
# masks and outlines match no key and are ignored.
RESTS = {
    "dapi": "decon_Export_Dapi Admin",
    "fish": "decon_Export_TRITC KSLY",
    "bf": "Export_transmitted_flatfield",
    "labels": "cellpose_labels",
}
# kept for backwards compatibility with the first notebook
SUFFIXES = {k: f"_{v}.tif" for k, v in RESTS.items()}
KEYS = tuple(RESTS)


def _norm(x, pct=99.9):
    """Per-image display normalisation (legacy; the pipeline uses raw values)."""
    x = x.astype(np.float32)
    return x / np.percentile(x, pct)


def list_fovs(data_path, prefix=PREFIX, exclude=()) -> dict[str, Path]:
    """Return {fov_id: folder} for every sub-folder whose name starts with `prefix`.

    fov_id is whatever follows the prefix (e.g. 'r3c7'). Sorted by fov_id.
    exclude: fov_ids to leave out (config data.exclude_fovs, e.g. ['004', '006']).
    """
    exclude = {str(e) for e in exclude}
    return {d.name[len(prefix):]: d
            for d in sorted(Path(data_path).iterdir())
            if d.is_dir() and d.name.startswith(prefix) and d.name[len(prefix):] not in exclude}


def match_key(name: str) -> str | None:
    """Return the channel key whose suffix `name` ends with, or None."""
    if name.startswith("._"):
        return None
    for key, rest in RESTS.items():
        if re.search(r"_" + re.escape(rest) + r"\s*\.tif$", name):
            return key
    return None


def find_files(folder) -> dict[str, list[Path]] | dict[str, Path | None]:
    """Return {key: path} by suffix; None if missing. Raises if a key matches > 1 file."""
    folder = Path(folder)
    hits: dict[str, list[Path]] = {k: [] for k in KEYS}
    for f in sorted(folder.glob("*.tif")):
        k = match_key(f.name)
        if k:
            hits[k].append(f)
    for k, v in hits.items():
        if len(v) > 1:
            raise ValueError(f"{folder.name}: {len(v)} files match key '{k}': {[p.name for p in v]}")
    return {k: (v[0] if v else None) for k, v in hits.items()}


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_fovs(data_path, expected_n: int | None = None, image_size: int = 1608,
               prefix=PREFIX, batch_id: int = 1, exclude=()) -> pd.DataFrame:
    """Check every FOV and return the manifest table. Fails loudly on any problem.

    Checks: all four keys present, exactly one file each, every image image_size x image_size,
    no two FOVs with identical DAPI files (MD5), and (optionally) the FOV count after `exclude`.
    Output columns: fov_id, folder, batch_id, dapi_md5, <key>_file for each key.
    """
    exclude = [str(e) for e in exclude]
    fovs = list_fovs(data_path, prefix, exclude)
    if exclude:
        print(f"excluded FOV folders (config data.exclude_fovs): {exclude}")
    if expected_n is not None and len(fovs) != expected_n:
        raise ValueError(f"Expected {expected_n} FOV folders, found {len(fovs)}: {list(fovs)}")
    rows, problems, seen = [], [], {}
    for fov, d in fovs.items():
        f = find_files(d)
        missing = [k for k, p in f.items() if p is None]
        if missing:
            problems.append(f"{fov}: missing {missing}")
            continue
        for k, p in f.items():
            with tifffile.TiffFile(p) as t:
                shape = t.series[0].shape
            if tuple(shape[-2:]) != (image_size, image_size) or len(shape) != 2:
                problems.append(f"{fov}: {k} has shape {shape}, expected ({image_size}, {image_size})")
        h = _md5(f["dapi"])
        if h in seen:
            problems.append(f"{fov}: DAPI file identical to {seen[h]} (MD5 {h})")
        seen[h] = fov
        rows.append({"fov_id": fov, "folder": str(d), "batch_id": batch_id, "dapi_md5": h,
                     **{f"{k}_file": p.name for k, p in f.items()}})
    if problems:
        raise ValueError("FOV check failed:\n  " + "\n  ".join(problems))
    man = pd.DataFrame(rows)
    print(f"{len(man)} FOVs OK: all four files present, {image_size} x {image_size}, no duplicate DAPI files")
    return man


def load_fov(data_path, fov, normalize=False) -> dict[str, np.ndarray]:
    """Return {'dapi','fish','bf': float32, 'labels': int32} for one FOV.

    normalize=False (pipeline default) keeps raw uint16 values cast to float32.
    normalize=True applies the legacy per-image display normalisation.
    """
    f = find_files(list_fovs(data_path)[fov])
    missing = [k for k, p in f.items() if p is None]
    if missing:
        raise FileNotFoundError(f"{fov}: missing {missing}")
    out = {k: tifffile.imread(p) for k, p in f.items()}
    for k in ("dapi", "fish", "bf"):
        out[k] = _norm(out[k]) if normalize else out[k].astype(np.float32)
    out["labels"] = out["labels"].astype(np.int32)
    return out

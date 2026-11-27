"""Build a 21-FOV mock dataset from real FOV folders, for local end-to-end smoke tests.

Each mock FOV is a rotation/flip (and, after the first 16, a mild intensity scaling) of one
real FOV, so file layout, sizes and naming match the real data. Not for any scientific use.

    python tests/make_mock_dataset.py <real_data_dir> <out_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import io  # noqa: E402


def main(src: str, out: str, n: int = 21) -> None:
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    real = list(io.list_fovs(src).items())
    k = 0
    for i in range(n):
        fov, folder = real[i % len(real)]
        tr = (i // len(real)) % 8
        scale = 1.0 + 0.05 * (i // (8 * len(real)) + (1 if i >= 8 * len(real) else 0))
        files = io.find_files(folder)
        r, c = i // 7 + 1, i % 7 + 1
        d = out / f"{io.PREFIX}r{r}c{c}"
        d.mkdir(exist_ok=True)
        token = f"r{r}c{c}" if i % 2 else f"{i:03d}"        # both naming styles
        for key, p in files.items():
            x = tifffile.imread(p)
            x = np.rot90(x, tr % 4)
            if tr >= 4:
                x = x[:, ::-1]
            if key != "labels" and scale != 1.0:
                x = np.clip(x.astype(np.float64) * scale, 0, 65535).astype(np.uint16)
            tifffile.imwrite(d / f"{io.PREFIX}{token}_{io.RESTS[key]}.tif", np.ascontiguousarray(x))
        k += 1
    print(f"wrote {k} mock FOVs to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

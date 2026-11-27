import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import utils  # noqa: E402


@pytest.fixture
def cfg():
    return utils.load_config(ROOT / "config.yaml")


@pytest.fixture
def toy_cells():
    """21 FOVs x 200 kept cells with a bimodal fish_score (~10% positive) and dapi_score."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(21):
        fov = f"r{i // 7 + 1}c{i % 7 + 1}"
        par = 0.04 + 0.12 * (i / 20)
        pos = rng.random(200) < par
        fish = np.where(pos, rng.lognormal(10, 0.3, 200), rng.lognormal(7.7, 0.2, 200))
        dapi = np.where(pos | (rng.random(200) < 0.03), rng.lognormal(9, 0.4, 200), rng.lognormal(6, 0.3, 200))
        for j in range(200):
            rows.append({"fov_id": fov, "cell_id": j + 1, "cell_uid": f"{fov}_{j + 1}", "fish_score": fish[j],
                         "dapi_score": dapi[j], "bleed_suspect": False, "wbc_suspect": j == 0, "kept": True,
                         "true_pos": bool(pos[j])})
    return pd.DataFrame(rows)

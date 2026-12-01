"""Per-FOV FISH normalisation (user decision, Nov 2026)."""
import numpy as np
import pandas as pd

from src import labels


def _cells(rng):
    rows = []
    for fov, gain in (("a", 1.0), ("b", 1.0), ("c", 3.0)):       # FOV c is 3x brighter overall
        s = np.r_[rng.normal(2000, 100, 90), rng.normal(20000, 2000, 10)] * gain
        rows.append(pd.DataFrame({"fov_id": fov, "cell_uid": [f"{fov}_{i}" for i in range(100)],
                                  "kept": True, "fish_score": s, "fish_score_p95": s * 0.8}))
    d = pd.concat(rows, ignore_index=True)
    d.loc[0, "kept"] = False                                      # dropped cells are scaled but not used for the median
    return d


def test_brightness_aligned_and_raw_kept(cfg):
    d = _cells(np.random.default_rng(0))
    out, tab = labels.normalise_fish_per_fov(d, cfg)
    med = out[out.kept].groupby("fov_id").fish_score.median()
    assert med.max() / med.min() < 1.05                          # uninfected peaks line up
    np.testing.assert_allclose(out.fish_score_raw, d.fish_score)
    np.testing.assert_allclose(out.fish_score / out.fish_norm_factor, d.fish_score)   # back to raw counts
    f = tab[tab.score == "fish_score"].set_index("fov_id").factor
    assert abs(f["c"] / f["a"] - 1 / 3) < 0.05
    assert "fish_score_p95_raw" in out and set(tab.score) == {"fish_score", "fish_score_p95"}


def test_switch_off(cfg):
    cfg = {**cfg, "labels": {**cfg["labels"], "fish_norm_per_fov": False}}
    d = _cells(np.random.default_rng(1))
    out, _ = labels.normalise_fish_per_fov(d, cfg)
    np.testing.assert_allclose(out.fish_score, d.fish_score)
    assert (out.fish_norm_factor == 1).all()


def test_localisation_accepts_per_cell_cutoffs():
    from src import gradcam
    maps = np.ones((2, 8, 8), np.float32); cell = np.ones((2, 8, 8), bool)
    fish = np.zeros((2, 8, 8), np.float32); fish[:, 3:5, 3:5] = 10
    tab, _ = gradcam.localisation(maps, cell, fish, np.array([5.0, 50.0]), n_random=5)
    assert tab.region_px.tolist() == [4, 0]

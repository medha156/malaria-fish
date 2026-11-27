"""Lockbox choice and grouped cross-validation splits (design doc: Splits).

splits.json:
{
  "lockbox": [fov, fov, fov], "dev": [18 fovs],
  "repeats": [{"repeat": r, "seed": r, "folds": [{"fold": k, "train": [...], "val": [...], "test": [...]}]}],
  "final": {"fit": [...16 fovs], "val": [...2 fovs]}
}
"train" is all 15 non-test FOVs (validation included); models fit on train minus val.
Folds are numbered 1..n_splits; repeats 0..2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .labels import otsu_cutoff


def provisional_otsu(cells: pd.DataFrame, score: str = "fish_score") -> tuple[pd.Series, pd.DataFrame, float]:
    """Provisional Otsu labelling over all kept cells of all FOVs.

    Used only to choose the lockbox and to stratify fold assignment (see Leakage audit).
    Returns (per-cell 0/1 Series, per-FOV parasitemia table, cutoff).
    """
    cut = otsu_cutoff(cells[score])
    pos = (cells[score] > cut).astype(int)
    par = pos.groupby(cells.fov_id).mean().rename("otsu_parasitemia").reset_index()
    return pos, par, cut


def choose_lockbox(fov_par: pd.DataFrame, n: int = 3, seed: int = 0) -> list[str]:
    """Rank FOVs by provisional parasitemia, cut into n thirds, pick one per third at random."""
    rng = np.random.default_rng(seed)
    ranked = fov_par.sort_values(["otsu_parasitemia", "fov_id"]).fov_id.tolist()
    return [str(rng.choice(part)) for part in np.array_split(np.array(ranked), n)]


def pick_val(train_fovs: list[str], n_val: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(sorted(train_fovs), size=n_val, replace=False).tolist())


def make_splits(cells: pd.DataFrame, cfg: dict) -> dict:
    """Build splits.json content from kept cells (columns fov_id, fish_score).

    Validation FOVs per fold are drawn at random with seed 1000*repeat + fold.
    """
    sp = cfg["splits"]
    pos, par, cut = provisional_otsu(cells)
    lockbox = choose_lockbox(par, sp["n_lockbox"], cfg["seed"])
    dev = sorted(f for f in par.fov_id if f not in lockbox)
    dcells = cells[cells.fov_id.isin(dev)].reset_index(drop=True)
    y = pos[cells.fov_id.isin(dev)].values
    groups = dcells.fov_id.values
    repeats = []
    for r in sp["repeats"]:
        sgkf = StratifiedGroupKFold(n_splits=sp["n_splits"], shuffle=True, random_state=r)
        folds = []
        for k, (tr, te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups), start=1):
            train = sorted(set(groups[tr]))
            test = sorted(set(groups[te]))
            folds.append({"fold": k, "train": train, "val": pick_val(train, sp["n_val_fovs"], 1000 * r + k), "test": test})
        repeats.append({"repeat": int(r), "seed": int(r), "folds": folds})
    final_val = pick_val(dev, sp["n_val_fovs"], cfg["seed"])
    splits = {"provisional_otsu_cutoff": cut, "lockbox": lockbox, "dev": dev, "repeats": repeats,
              "final": {"fit": [f for f in dev if f not in final_val], "val": final_val},
              "fov_parasitemia_otsu": dict(zip(par.fov_id, par.otsu_parasitemia.round(4)))}
    check_leakage(splits)
    return splits


def check_leakage(splits: dict) -> None:
    """Assert: no FOV in both train and test of any fold; val within train; lockbox in no fold;
    every dev FOV is a test FOV exactly once per repeat."""
    lock = set(splits["lockbox"])
    dev = set(splits["dev"])
    assert not lock & dev, f"lockbox FOVs also in dev: {lock & dev}"
    for rep in splits["repeats"]:
        seen = []
        for f in rep["folds"]:
            tr, va, te = set(f["train"]), set(f["val"]), set(f["test"])
            assert not tr & te, f"repeat {rep['repeat']} fold {f['fold']}: FOV in train and test: {tr & te}"
            assert va <= tr, f"repeat {rep['repeat']} fold {f['fold']}: val not inside train"
            assert not (tr | te) & lock, f"repeat {rep['repeat']} fold {f['fold']}: lockbox FOV used"
            assert tr | te == dev, f"repeat {rep['repeat']} fold {f['fold']}: train+test != dev"
            seen += f["test"]
        assert sorted(seen) == sorted(dev), f"repeat {rep['repeat']}: each dev FOV must be test exactly once"
    fin = splits["final"]
    assert not set(fin["fit"]) & set(fin["val"]) and set(fin["fit"]) | set(fin["val"]) == dev


def iter_folds(splits: dict, repeats=None, folds=None):
    """Yield (repeat, fold, fit_fovs, val_fovs, test_fovs); fit = train minus val."""
    for rep in splits["repeats"]:
        if repeats is not None and rep["repeat"] not in repeats:
            continue
        for f in rep["folds"]:
            if folds is not None and f["fold"] not in folds:
                continue
            fit = [x for x in f["train"] if x not in f["val"]]
            yield rep["repeat"], f["fold"], fit, f["val"], f["test"]

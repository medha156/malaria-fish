"""No FOV may appear in both training and test data of any fold; labels are fitted on training FOVs only."""
import copy
import inspect

import numpy as np
import pytest

from src import labels, segment_qc, splits


def test_splits_have_no_leakage(toy_cells, cfg):
    sp = splits.make_splits(toy_cells, cfg)
    splits.check_leakage(sp)
    assert len(sp["lockbox"]) == 3 and len(sp["dev"]) == 18
    for rep in sp["repeats"]:
        assert len(rep["folds"]) == 6
        for f in rep["folds"]:
            assert not set(f["train"]) & set(f["test"])
            assert set(f["val"]) <= set(f["train"]) and len(f["val"]) == 2
            assert not set(f["train"] + f["test"]) & set(sp["lockbox"])
    # lockbox: one FOV per parasitemia third
    par = sp["fov_parasitemia_otsu"]
    ranked = sorted(par, key=lambda f: (par[f], f))
    thirds = [ranked[0:7], ranked[7:14], ranked[14:21]]
    assert all(sum(l in t for l in sp["lockbox"]) == 1 for t in thirds)


def test_leakage_check_catches_overlap(toy_cells, cfg):
    sp = splits.make_splits(toy_cells, cfg)
    bad = copy.deepcopy(sp)
    f = bad["repeats"][0]["folds"][0]
    f["train"].append(f["test"][0])
    with pytest.raises(AssertionError):
        splits.check_leakage(bad)
    bad = copy.deepcopy(sp)
    bad["repeats"][0]["folds"][0]["train"].append(sp["lockbox"][0])
    with pytest.raises(AssertionError):
        splits.check_leakage(bad)


def test_gmm_ignores_test_fovs(toy_cells, cfg):
    """Changing test-FOV scores must not change the fold's labels on training FOVs."""
    sp = splits.make_splits(toy_cells, cfg)
    f = sp["repeats"][0]["folds"][0]
    roles = {"train": [x for x in f["train"] if x not in f["val"]], "val": f["val"], "test": f["test"]}
    a, fa = labels.label_cells(toy_cells, f["train"], roles, cfg)
    mod = toy_cells.copy()
    mod.loc[mod.fov_id.isin(f["test"]), "fish_score"] *= 50
    b, fb = labels.label_cells(mod, f["train"], roles, cfg)
    assert fa["fish"].cutoff == pytest.approx(fb["fish"].cutoff)
    tr = a.role == "train"
    assert (a.loc[tr, "label_fish"].values == b.loc[tr, "label_fish"].values).all()


def test_all_labels_and_uncertain_band(toy_cells, cfg):
    sp = splits.make_splits(toy_cells, cfg)
    lab, summ = labels.make_all_labels(toy_cells, sp, cfg)
    assert set(lab.label_fish) <= {"positive", "negative", "uncertain"}
    oof = labels.out_of_fold(lab, 0)
    assert len(oof) == toy_cells.fov_id.isin(sp["dev"]).sum()
    # each dev cell is a test cell exactly once per repeat
    t = lab[(lab.role == "test")]
    assert t.groupby(["repeat", "cell_uid"]).size().max() == 1
    # p thresholds
    pos = lab[lab.label_fish == "positive"]
    assert (pos.p_fish >= cfg["labels"]["p_pos"]).all()
    assert lab.loc[lab.cell_uid == toy_cells.cell_uid[0], "excluded"].all()    # wbc_suspect
    # recovers the simulated truth reasonably
    m = oof.merge(toy_cells[["cell_uid", "true_pos"]], on="cell_uid")
    clear = m[m.label_fish != "uncertain"]
    assert ((clear.label_fish == "positive") == clear.true_pos).mean() > 0.97


def test_blur_flag_is_label_free():
    """The pooled blur cutoff may only see BF-derived values (Leakage audit)."""
    params = list(inspect.signature(segment_qc.flag_blurry).parameters)
    assert params == ["lapvar", "kept", "pct"]

"""Metrics, operating point, CNN shapes and a 1-epoch resumable training run on synthetic crops."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src import cnn, evaluate, gradcam


def test_choose_threshold():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(50), np.zeros(450)]
    p = np.r_[rng.uniform(0.3, 1, 50), rng.uniform(0, 0.6, 450)]
    t = evaluate.choose_threshold(y, p, 0.9)
    assert (p[y == 1] >= t).mean() >= 0.9
    # any higher threshold breaks the sensitivity target
    higher = np.sort(p[p > t])[0]
    assert (p[y == 1] >= higher).mean() < 0.9


def test_point_metrics():
    m = evaluate.point_metrics([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.1], [1, 0, 1, 0])
    assert m["sensitivity"] == 0.5 and m["specificity"] == 0.5 and m["tp"] == 1


def test_resnet_shapes():
    for ch in (1, 2):
        m = cnn.build_resnet(ch, pretrained=False)
        x = torch.zeros(2, ch, 96, 96)
        feats = {}
        m.net.layer4.register_forward_hook(lambda mod, i, o: feats.update(l4=o.shape) and None)
        assert m(x).shape == (2,)
        assert tuple(feats["l4"][-2:]) == (12, 12)
    assert cnn.SmallCNN(1)(torch.zeros(3, 1, 96, 96)).shape == (3,)
    assert cnn.build_resnet(1, False, "std", 224)(torch.zeros(1, 1, 96, 96)).shape == (1,)


class _Store:
    def __init__(self, uids, rng):
        self.index = {u: i for i, u in enumerate(uids)}
        n = len(uids)
        self.ch = {"bf": 1 - rng.random((n, 96, 96)).astype(np.float32) * 0.3,
                   "meas": np.ones((n, 96, 96), np.float32)}

    def stack(self, uids, chans):
        i = [self.index[u] for u in uids]
        return np.stack([self.ch[c][i] for c in chans], 1).astype(np.float32)


def test_train_resume_and_gradcam(tmp_path, cfg):
    rng = np.random.default_rng(0)
    fovs = [f"f{i}" for i in range(6)]
    rows = []
    for f in fovs:
        for j in range(24):
            rows.append({"cell_uid": f"{f}_{j}", "fov_id": f, "label_fish": "positive" if j < 6 else "negative",
                         "call_dapi": "negative", "excluded": False,
                         "role": "val" if f in ("f4",) else "test" if f == "f5" else "train"})
    lab = pd.DataFrame(rows)
    store = _Store(lab.cell_uid, rng)
    cells = lab.assign(kept=True, blurry=False, crenated=False)
    c = {**cfg, "cnn": {**cfg["cnn"], "pretrained": False, "num_workers": 0, "batch_size": 32,
                        "resnet": {**cfg["cnn"]["resnet"], "max_epochs": 2, "warmup_epochs": 1}}}
    d = tmp_path / "run"
    p = cnn.train_run("C2", store, lab, cells, 0, 1, ["f0", "f1", "f2", "f3"], ["f4"], ["f5"], 0, c, d, verbose=False)
    assert set(p.role) == {"val", "test"} and p.p.between(0, 1).all()
    info = json.loads((d / "done.json").read_text())
    assert info["epochs_run"] == 2 and (d / "best.pt").exists()
    # a second call skips the finished run
    p2 = cnn.train_run("C2", store, lab, cells, 0, 1, ["f0", "f1", "f2", "f3"], ["f4"], ["f5"], 0, c, d, verbose=False)
    assert np.allclose(p.p, p2.p)
    m = cnn.load_model("C2", c, d / "best.pt", torch.device("cpu"))
    x = store.stack(lab.cell_uid[:4], ["bf"])
    maps = gradcam.gradcam_maps(m, x)
    assert maps.shape == (4, 96, 96)
    fish = np.zeros((4, 96, 96)); fish[:, 40:50, 40:50] = 10
    tab, mm = gradcam.localisation(maps, np.ones((4, 96, 96), bool), fish, 5.0, n_random=5)
    assert tab.energy_ratio.notna().all()

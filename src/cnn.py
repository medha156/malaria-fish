"""CNNs C1-C5 and CNN ablations (design doc: CNNs; ablations A1-A5, A6, A10).

Every run is one (experiment, repeat, fold, seed). Runs save a checkpoint to Drive every epoch
and write done.json when finished; calling train_run again skips finished runs and resumes
unfinished ones from their last epoch.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

from .crops import BG
from .evaluate import choose_threshold

# --------------------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------------------

EXPERIMENTS: dict[str, dict] = {
    "C1": {"arch": "small", "channels": ["bf"]},
    "C2": {"arch": "resnet", "channels": ["bf"], "main": True},
    "C3": {"arch": "resnet", "channels": ["dapi"]},
    "C4": {"arch": "resnet", "channels": ["bf", "dapi"]},
    "C5": {"arch": "resnet", "channels": ["fish"]},
    # ablations (seed 0 only; compared with C2 seed 0)
    "A1": {"arch": "resnet", "channels": ["bf"], "label_col": "label_otsu"},
    "A2": {"arch": "resnet_std", "channels": ["bf"], "upsample": 224},
    "A3": {"arch": "resnet", "channels": ["bf_raw", "meas"]},
    "A4": {"arch": "resnet", "channels": ["bf"], "norm": "per_fov"},
    "A5": {"arch": "resnet", "channels": ["bf"], "drop_flags": ["blurry", "crenated"]},
    "A6_p95": {"arch": "resnet", "channels": ["bf"], "label_col": "label_fish_p95"},
    "A6_p99_5": {"arch": "resnet", "channels": ["bf"], "label_col": "label_fish_p99_5"},
    "A6_max": {"arch": "resnet", "channels": ["bf"], "label_col": "label_fish_max"},
    "A10": {"arch": "resnet", "channels": ["bf"], "drop_discordant_train": True},
}
CORE = ["C2", "C1", "C3", "C4", "C5"]
NO_NORM = {"meas", "own"}


def seeds_for(exp: str, cfg: dict) -> list[int]:
    return cfg["cnn"]["seeds_main"] if EXPERIMENTS[exp].get("main") else cfg["cnn"]["seeds_other"]


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------


class SmallCNN(nn.Module):
    """C1: 4 blocks of conv3x3-BN-ReLU-conv3x3-BN-ReLU-maxpool (32/64/128/256), GAP, dropout, linear."""

    def __init__(self, in_ch: int, dropout: float = 0.3):
        super().__init__()
        layers, c = [], in_ch
        for w in (32, 64, 128, 256):
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c = w
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(256, 1)

    def forward(self, x):
        x = self.features(x).mean(dim=(2, 3))
        return self.fc(self.drop(x)).squeeze(1)


class ResNetBinary(nn.Module):
    """torchvision ResNet-18 with a 1-logit head; forward returns logits of shape (N,)."""

    def __init__(self, net: nn.Module, upsample: int | None = None):
        super().__init__()
        self.net = net
        self.upsample = upsample

    def forward(self, x):
        if self.upsample:
            x = F.interpolate(x, size=(self.upsample, self.upsample), mode="bilinear", align_corners=False)
        return self.net(x).squeeze(1)


def build_resnet(in_ch: int, pretrained: bool, stem: str = "mod", upsample: int | None = None) -> ResNetBinary:
    """ResNet-18, ImageNet-pretrained.

    stem='mod' (C2-C5): conv1 -> 3x3 stride 1, max-pool removed. The new conv1 is initialised
    from the pretrained 7x7 RGB filters: averaged over RGB, centre 3x3 taken, repeated once per
    input channel and divided by in_ch (keeps the activation scale).
    stem='std' (A2): standard 7x7 stride-2 conv + max-pool, same channel averaging; input
    upsampled to `upsample` px.
    """
    import torchvision

    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = torchvision.models.resnet18(weights=weights)
    w = net.conv1.weight.data.mean(dim=1, keepdim=True)              # (64, 1, 7, 7)
    if stem == "mod":
        conv = nn.Conv2d(in_ch, 64, 3, stride=1, padding=1, bias=False)
        w = w[:, :, 2:5, 2:5]
        net.maxpool = nn.Identity()
    else:
        conv = nn.Conv2d(in_ch, 64, 7, stride=2, padding=3, bias=False)
    if pretrained:
        conv.weight.data = w.repeat(1, in_ch, 1, 1) / in_ch
    net.conv1 = conv
    net.fc = nn.Linear(512, 1)
    return ResNetBinary(net, upsample)


def build_model(exp: str, cfg: dict) -> nn.Module:
    e = EXPERIMENTS[exp]
    n = len(e["channels"])
    if e["arch"] == "small":
        return SmallCNN(n, cfg["cnn"]["small"]["dropout"])
    return build_resnet(n, cfg["cnn"]["pretrained"], "std" if e["arch"] == "resnet_std" else "mod", e.get("upsample"))


def gradcam_layer(model: nn.Module):
    """Target layer for Grad-CAM: the last block of layer4."""
    return model.net.layer4[-1]


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


def norm_stats(x: np.ndarray, meas: np.ndarray, channels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std over in-mask pixels of the given crops (N, C, H, W)."""
    m = meas.astype(bool)
    mean, std = [], []
    for j, c in enumerate(channels):
        if c in NO_NORM:
            mean.append(0.0)
            std.append(1.0)
            continue
        v = x[:, j][m]
        mean.append(float(v.mean()))
        std.append(float(v.std() + 1e-6))
    return np.array(mean, np.float32), np.array(std, np.float32)


class CellDataset(Dataset):
    """Crops (raw values) -> augmentation (train only) -> z-score with given per-channel stats.

    mean/std: (C,) for fold-level stats, or (N, C) for per-FOV stats (A4).
    """

    def __init__(self, x: np.ndarray, meas: np.ndarray, y: np.ndarray, channels: list[str],
                 mean: np.ndarray, std: np.ndarray, augment: bool, aug_cfg: dict, seed: int = 0):
        self.x, self.meas, self.y = x, meas.astype(bool), y.astype(np.float32)
        self.channels, self.augment, self.a = channels, augment, aug_cfg
        self.mean = mean if mean.ndim == 2 else np.broadcast_to(mean, (len(x), len(channels)))
        self.std = std if std.ndim == 2 else np.broadcast_to(std, (len(x), len(channels)))
        self.rng = np.random.default_rng(seed)
        self.bg = np.array([BG[c] for c in channels], np.float32)

    def __len__(self):
        return len(self.x)

    def _aug(self, x: np.ndarray, m: np.ndarray) -> np.ndarray:
        r = self.rng
        k = int(r.integers(4))
        x = np.rot90(x, k, axes=(1, 2))
        m = np.rot90(m, k)
        if r.random() < 0.5:
            x, m = x[:, :, ::-1], m[:, ::-1]
        ang = r.uniform(-self.a["max_rotation_deg"], self.a["max_rotation_deg"])
        x = np.stack([ndi.rotate(x[j], ang, reshape=False, order=0 if c in NO_NORM else 1,
                                 mode="constant", cval=float(self.bg[j])) for j, c in enumerate(self.channels)])
        m = ndi.rotate(m.astype(np.float32), ang, reshape=False, order=0) > 0.5
        jit = self.a["jitter"]
        for j, c in enumerate(self.channels):
            if c in NO_NORM:
                continue
            v = x[j]
            if c.startswith("bf") and self.a["bf_blur_sigma_max"] > 0:
                v = ndi.gaussian_filter(v, r.uniform(0, self.a["bf_blur_sigma_max"]))
            inside = v[m] if m.any() else v.ravel()
            mu = inside.mean()
            b, ct = r.uniform(1 - jit, 1 + jit), r.uniform(1 - jit, 1 + jit)
            vj = ((v - mu) * ct + mu) * b
            x[j] = np.where(m, vj, self.bg[j]) if c != "bf_raw" else vj
        return np.ascontiguousarray(x)

    def __getitem__(self, i):
        x = self.x[i].copy()
        if self.augment:
            x = self._aug(x, self.meas[i])
        x = (x - self.mean[i][:, None, None]) / self.std[i][:, None, None]
        return torch.from_numpy(x.astype(np.float32)), torch.tensor(self.y[i])


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


def _worker_init(_wid: int) -> None:
    """Give every DataLoader worker its own augmentation RNG (torch seeds each worker differently)."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))


def _hp(exp: str, cfg: dict) -> dict:
    return cfg["cnn"]["small"] if EXPERIMENTS[exp]["arch"] == "small" else cfg["cnn"]["resnet"]


def make_optimizer(model: nn.Module, exp: str, cfg: dict):
    hp = _hp(exp, cfg)
    if EXPERIMENTS[exp]["arch"] == "small":
        return torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    new = list(model.net.conv1.parameters()) + list(model.net.fc.parameters())
    new_ids = {id(p) for p in new}
    old = [p for p in model.parameters() if id(p) not in new_ids]
    return torch.optim.AdamW([{"params": old, "lr": hp["lr_backbone"]}, {"params": new, "lr": hp["lr_new"]}],
                             weight_decay=hp["weight_decay"])


def lr_lambda(warmup: int, total: int):
    def f(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        prog = (epoch - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return f


def _predict(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out.append(torch.sigmoid(model(xb).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def select_cells(labels: pd.DataFrame, cells: pd.DataFrame, exp: str, fit_fovs, val_fovs, test_fovs,
                 test_role: str = "test", max_train: int | None = None, seed: int = 0):
    """Fit / val / test rows for one fold, applying the experiment's label scheme and filters."""
    e = EXPERIMENTS[exp]
    col = e.get("label_col", "label_fish")
    lab = labels.copy()
    lab["y_train"] = np.where(lab[col] == "positive", 1.0, np.where(lab[col] == "negative", 0.0, np.nan))
    if e.get("drop_flags"):
        flagged = cells.loc[cells[e["drop_flags"]].any(axis=1), "cell_uid"]
        lab = lab[~lab.cell_uid.isin(flagged)]
    fit = lab[lab.fov_id.isin(fit_fovs) & (lab.role == "train") & ~lab.excluded & lab.y_train.notna()]
    if e.get("drop_discordant_train"):
        disc = (fit.call_dapi != "uncertain") & (fit.label_fish != "uncertain") & \
               ((fit.call_dapi == "positive") != (fit.label_fish == "positive"))
        fit = fit[~disc]
    if max_train and len(fit) > max_train:
        fit = fit.sample(max_train, random_state=seed)
    val = lab[lab.fov_id.isin(val_fovs) & (lab.role == "val") & ~lab.excluded & lab.y_train.notna()]
    test = lab[lab.fov_id.isin(test_fovs) & (lab.role == test_role)]
    return fit, val, test


def train_run(exp: str, store, labels: pd.DataFrame, cells: pd.DataFrame, repeat: int, fold: int,
              fit_fovs, val_fovs, test_fovs, seed: int, cfg: dict, run_dir: Path,
              test_role: str = "test", device: torch.device | None = None, verbose: bool = True) -> pd.DataFrame:
    """Train (or resume / skip) one run and return its val + test predictions.

    labels: label rows of this (repeat, fold). store: CropStore. run_dir: Drive folder of the run.
    Files in run_dir: last.pt (every epoch), best.pt, history.csv, preds.parquet, done.json.
    """
    from .utils import set_seed

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "done.json").exists():
        return pd.read_parquet(run_dir / "preds.parquet")
    set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e, hp, c = EXPERIMENTS[exp], _hp(exp, cfg), cfg["cnn"]
    fit, val, test = select_cells(labels, cells, exp, fit_fovs, val_fovs, test_fovs, test_role,
                                  c.get("max_train_cells"), seed)
    if fit.y_train.sum() == 0 or val.y_train.sum() == 0:
        raise ValueError(f"{exp} r{repeat}f{fold}s{seed}: no positives in fit or validation set (stop and ask).")
    ch = e["channels"]
    xs = {k: store.stack(d.cell_uid, ch) for k, d in (("fit", fit), ("val", val), ("test", test))}
    ms = {k: store.stack(d.cell_uid, ["meas"])[:, 0] for k, d in (("fit", fit), ("val", val), ("test", test))}
    if e.get("norm") == "per_fov":
        stats = {}
        for k, d in (("fit", fit), ("val", val), ("test", test)):
            mu = np.zeros((len(d), len(ch)), np.float32)
            sd = np.ones((len(d), len(ch)), np.float32)
            for fov in d.fov_id.unique():
                allc = cells[(cells.fov_id == fov) & cells.kept].cell_uid
                allc = [u for u in allc if u in store.index]
                m_, s_ = norm_stats(store.stack(allc, ch), store.stack(allc, ["meas"])[:, 0], ch)
                sel = (d.fov_id == fov).values
                mu[sel], sd[sel] = m_, s_
            stats[k] = (mu, sd)
        norm_info = "per_fov"
    else:
        m_, s_ = norm_stats(xs["fit"], ms["fit"], ch)
        stats = {k: (m_, s_) for k in xs}
        norm_info = {"mean": m_.tolist(), "std": s_.tolist()}
    a = c["augment"]
    nw = c["num_workers"]
    ds_fit = CellDataset(xs["fit"], ms["fit"], fit.y_train.values, ch, *stats["fit"], True, a, seed)
    mk = lambda k, d: DataLoader(CellDataset(xs[k], ms[k], np.nan_to_num(d.y_train.values), ch, *stats[k], False, a),
                                 batch_size=c["batch_size"], shuffle=False, num_workers=nw)
    g = torch.Generator().manual_seed(seed)
    dl_fit = DataLoader(ds_fit, batch_size=c["batch_size"], shuffle=True, num_workers=nw, generator=g,
                        drop_last=len(ds_fit) > c["batch_size"], worker_init_fn=_worker_init if nw > 0 else None)
    dl_val, dl_test = mk("val", val), mk("test", test)

    model = build_model(exp, cfg).to(device)
    opt = make_optimizer(model, exp, cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(hp["warmup_epochs"], hp["max_epochs"]))
    pos_w = torch.tensor((fit.y_train == 0).sum() / max((fit.y_train == 1).sum(), 1), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start, best, bad, hist = 0, -1.0, 0, []
    if (run_dir / "last.pt").exists():
        st = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start, best, bad, hist = st["epoch"] + 1, st["best"], st["bad"], st["hist"]
        ds_fit.rng = np.random.default_rng(seed + start)
        if verbose:
            print(f"  resuming {exp} r{repeat}f{fold}s{seed} at epoch {start}")
    for ep in range(start, hp["max_epochs"]):
        if bad >= hp["patience"]:
            break
        t0 = time.time()
        model.train()
        tot, n = 0.0, 0
        for xb, yb in dl_fit:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(xb).float(), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(yb)
            n += len(yb)
        sched.step()
        pv = _predict(model, dl_val, device)
        ap = average_precision_score(val.y_train.values, pv)
        vloss = float(F.binary_cross_entropy(torch.tensor(pv).clamp(1e-6, 1 - 1e-6), torch.tensor(val.y_train.values, dtype=torch.float32)))
        improved = ap > best
        if improved:
            best, bad = ap, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            bad += 1
        hist.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_loss": vloss, "val_pr_auc": ap,
                     "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0})
        tmp = run_dir / "last.pt.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep, "best": best, "bad": bad, "hist": hist}, tmp)
        tmp.replace(run_dir / "last.pt")
        if verbose:
            print(f"  {exp} r{repeat}f{fold}s{seed} ep {ep:2d} loss {hist[-1]['train_loss']:.3f} "
                  f"val PR-AUC {ap:.3f}{' *' if improved else ''} ({hist[-1]['seconds']:.0f}s)")
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    pv, pt = _predict(model, dl_val, device), _predict(model, dl_test, device)
    t = choose_threshold(val.y_train.values, pv, cfg["eval"]["target_sensitivity"])
    cols = ["cell_uid", "fov_id", "label_fish", "excluded", "y_train"]
    preds = pd.concat([val[cols].assign(role="val", p=pv), test[cols].assign(role=test_role, p=pt)], ignore_index=True)
    preds = preds.assign(model=exp, repeat=repeat, fold=fold, seed=seed, t=t)
    preds.to_parquet(run_dir / "preds.parquet", index=False)
    pd.DataFrame(hist).to_csv(run_dir / "history.csv", index=False)
    best_ep = int(pd.DataFrame(hist).val_pr_auc.idxmax()) if hist else -1
    (run_dir / "done.json").write_text(json.dumps({
        "exp": exp, "repeat": repeat, "fold": fold, "seed": seed, "best_epoch": best_ep, "best_val_pr_auc": best,
        "epochs_run": len(hist), "max_epochs": hp["max_epochs"], "t": t, "n_fit": len(fit),
        "n_fit_pos": int(fit.y_train.sum()), "norm": norm_info,
        "seconds_total": float(sum(h["seconds"] for h in hist)),
        "near_ceiling": bool(best_ep >= hp["max_epochs"] - 3)}, indent=2))
    (run_dir / "last.pt").unlink(missing_ok=True)       # best.pt is kept for Grad-CAM
    return preds


def combine_seeds(preds: pd.DataFrame, exp: str, target_sens: float) -> pd.DataFrame:
    """Seed-averaged predictions for a multi-seed experiment (the "C2 prediction").

    p = mean over seeds; t re-chosen per (repeat, fold) on the seed-averaged validation p.
    Returns rows with model = exp, seed = -1. Per-seed rows should be renamed <exp>_seed<k>.
    """
    keys = ["repeat", "fold", "role", "cell_uid", "fov_id", "label_fish", "excluded", "y_train"]
    avg = preds.groupby(keys, dropna=False).p.mean().reset_index()
    out = []
    for (r, k), g in avg.groupby(["repeat", "fold"]):
        v = g[g.role == "val"]
        t = choose_threshold(v.y_train.values, v.p.values, target_sens)
        out.append(g.assign(t=t))
    return pd.concat(out, ignore_index=True).assign(model=exp, seed=-1)


def run_dir_for(base: Path, exp: str, repeat: int, fold: int, seed: int) -> Path:
    tag = "final" if repeat < 0 else f"r{repeat}f{fold}"
    return Path(base) / "cnn" / exp / f"{tag}_s{seed}"


def load_model(exp: str, cfg: dict, ckpt: Path, device=None) -> nn.Module:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = build_model(exp, {**cfg, "cnn": {**cfg["cnn"], "pretrained": False}})
    m.load_state_dict(torch.load(ckpt, map_location=device))
    return m.to(device).eval()

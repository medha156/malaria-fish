"""Metrics, operating point, cluster-bootstrap CIs, paired differences, parasitemia, plots.

Prediction table schema (every B and C model writes this; one row per cell x repeat x fold x seed):
    model, repeat, fold, seed, role ('val'/'test'/'lockbox'), cell_uid, fov_id, p, t,
    y_train (label scheme the model was trained on, 1/0/NaN), label_fish (default L1 label), excluded
`t` is the fold's operating point, chosen on that fold's validation FOVs.
Main metrics use test rows with label_fish in {positive, negative} and excluded == False.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .utils import wilson_ci

# ------------------------------------------------------------------------------------------
# operating point and point metrics
# ------------------------------------------------------------------------------------------


def choose_threshold(y, p, target_sens: float = 0.90) -> float:
    """Highest t whose sensitivity (p >= t) on (y, p) is >= target_sens, i.e. the best specificity.

    Never call this on test data.
    """
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ok = ~np.isnan(y)
    y, p = y[ok], p[ok]
    pos = np.sort(p[y == 1])[::-1]
    if len(pos) == 0:
        raise ValueError("No positives in the validation data; cannot choose t.")
    k = int(np.ceil(target_sens * len(pos)))          # need at least k positives at or above t
    return float(pos[k - 1])


def confusion(y, yhat) -> dict:
    y = np.asarray(y, int)
    yhat = np.asarray(yhat, int)
    return {"tp": int(((yhat == 1) & (y == 1)).sum()), "fp": int(((yhat == 1) & (y == 0)).sum()),
            "fn": int(((yhat == 0) & (y == 1)).sum()), "tn": int(((yhat == 0) & (y == 0)).sum())}


def _div(a, b):
    return a / b if b else float("nan")


def point_metrics(y, p, yhat) -> dict:
    """PR-AUC, ROC-AUC, sensitivity, specificity, precision, F1, accuracy and the 2x2 counts."""
    y = np.asarray(y, int)
    c = confusion(y, yhat)
    sens = _div(c["tp"], c["tp"] + c["fn"])
    spec = _div(c["tn"], c["tn"] + c["fp"])
    prec = _div(c["tp"], c["tp"] + c["fp"])
    both = len(np.unique(y)) == 2
    return {"pr_auc": average_precision_score(y, p) if both else float("nan"),
            "roc_auc": roc_auc_score(y, p) if both else float("nan"),
            "sensitivity": sens, "specificity": spec, "precision": prec,
            "f1": _div(2 * prec * sens, prec + sens) if not np.isnan(prec + sens) else float("nan"),
            "accuracy": _div(c["tp"] + c["tn"], len(y)), "n": len(y), "n_pos": int(y.sum()), **c}


def scored(preds: pd.DataFrame, label_col: str = "label_fish", role: str = "test") -> pd.DataFrame:
    """Rows that enter metrics: given role, clear label, not excluded; adds y and yhat."""
    d = preds[(preds.role == role) & preds[label_col].isin(["positive", "negative"]) & ~preds.excluded].copy()
    d["y"] = (d[label_col] == "positive").astype(int)
    d["yhat"] = (d.p >= d.t).astype(int)
    return d


# ------------------------------------------------------------------------------------------
# aggregation: pooled out-of-fold (+ cluster bootstrap), fold mean +- std
# ------------------------------------------------------------------------------------------

METRICS = ["pr_auc", "roc_auc", "sensitivity", "specificity", "precision", "f1", "accuracy"]


def _fast_metrics(y, p, yhat) -> np.ndarray:
    y = y.astype(bool)
    tp = (yhat & y).sum(); fp = (yhat & ~y).sum(); fn = (~yhat & y).sum(); tn = (~yhat & ~y).sum()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) > 0 else np.nan
    if y.all() or not y.any():
        return np.array([np.nan, np.nan, sens, spec, prec, f1, (tp + tn) / len(y)])
    return np.array([average_precision_score(y, p), roc_auc_score(y, p), sens, spec, prec, f1, (tp + tn) / len(y)])


def pooled_metrics(d: pd.DataFrame) -> dict:
    """Pooled out-of-fold metrics: once per repeat over all test cells, then the mean of repeats."""
    per = [_fast_metrics(g.y.values, g.p.values, g.yhat.values.astype(bool)) for _, g in d.groupby("repeat")]
    return dict(zip(METRICS, np.nanmean(per, axis=0)))


def cluster_bootstrap(d: pd.DataFrame, n_boot: int = 2000, seed: int = 0, stat=None) -> np.ndarray:
    """Resample FOVs with replacement n_boot times; recompute the pooled statistic each time.

    `stat(sub_df) -> 1-D array` defaults to the METRICS vector averaged over repeats.
    Returns an (n_boot, k) array.
    """
    rng = np.random.default_rng(seed)
    fovs = np.array(sorted(d.fov_id.unique()))
    reps = sorted(d.repeat.unique())
    # index per (repeat, fov) once
    idx = {(r, f): np.flatnonzero((d.repeat.values == r) & (d.fov_id.values == f)) for r in reps for f in fovs}
    y, p, yh = d.y.values, d.p.values, d.yhat.values.astype(bool)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(fovs, size=len(fovs), replace=True)
        vals = []
        for r in reps:
            ii = np.concatenate([idx[(r, f)] for f in pick])
            if stat is None:
                vals.append(_fast_metrics(y[ii], p[ii], yh[ii]))
            else:
                vals.append(stat(d.iloc[ii]))
        out.append(np.nanmean(vals, axis=0))
    return np.asarray(out)


def fold_metrics(d: pd.DataFrame) -> pd.DataFrame:
    """Metrics on each (repeat, fold) test set."""
    rows = []
    for (r, k), g in d.groupby(["repeat", "fold"]):
        rows.append({"repeat": r, "fold": k, **dict(zip(METRICS, _fast_metrics(g.y.values, g.p.values, g.yhat.values.astype(bool))))})
    return pd.DataFrame(rows)


def results_row(d: pd.DataFrame, model: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """One results-table row: pooled metric with 95% cluster-bootstrap CI, and fold mean +- std."""
    pooled = pooled_metrics(d)
    boot = cluster_bootstrap(d, n_boot, seed)
    fm = fold_metrics(d)
    row = {"model": model, "n_cells": int(d.groupby("repeat").size().mean()),
           "n_pos": int(d.groupby("repeat").y.sum().mean()), "n_fovs": d.fov_id.nunique()}
    for i, m in enumerate(METRICS):
        row[m] = pooled[m]
        row[f"{m}_lo"], row[f"{m}_hi"] = np.nanpercentile(boot[:, i], [2.5, 97.5])
        row[f"{m}_fold_mean"], row[f"{m}_fold_std"] = fm[m].mean(), fm[m].std()
    c = confusion(d.y, d.yhat)
    row.update({k: v / d.repeat.nunique() for k, v in c.items()})
    par = parasitemia_table(d)
    err = par.pred_pct - par.fish_pct
    row["parasitemia_err_mean"], row["parasitemia_err_std"], row["parasitemia_mae"] = err.mean(), err.std(), err.abs().mean()
    return row


def paired_difference(da: pd.DataFrame, db: pd.DataFrame, metric: str = "pr_auc", n_boot: int = 2000, seed: int = 0) -> dict:
    """Bootstrap the difference metric(A) - metric(B) on the same resampled FOVs.

    da/db: scored() test rows of two models. Only (repeat, cell_uid) present in both are used.
    """
    key = ["repeat", "cell_uid"]
    m = da.merge(db[key + ["p", "yhat"]], on=key, suffixes=("", "_b"))
    j = METRICS.index(metric)

    def stat(sub):
        a = _fast_metrics(sub.y.values, sub.p.values, sub.yhat.values.astype(bool))[j]
        b = _fast_metrics(sub.y.values, sub.p_b.values, sub.yhat_b.values.astype(bool))[j]
        return np.array([a - b])

    point = np.nanmean([stat(g)[0] for _, g in m.groupby("repeat")])
    boot = cluster_bootstrap(m, n_boot, seed, stat=stat)[:, 0]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"metric": metric, "diff": point, "lo": lo, "hi": hi, "excludes_0": bool(lo > 0 or hi < 0), "n_cells": len(m)}


# ------------------------------------------------------------------------------------------
# parasitemia, calibration, flag splits
# ------------------------------------------------------------------------------------------


def parasitemia_table(d: pd.DataFrame) -> pd.DataFrame:
    """Per FOV (averaged over repeats): predicted (share p >= t, and mean p) vs FISH-measured, in %.

    Same cells for both: kept, not uncertain, not excluded (what scored() returns).
    """
    g = d.groupby(["repeat", "fov_id"]).agg(pred_pct=("yhat", "mean"), meanp_pct=("p", "mean"),
                                           fish_pct=("y", "mean"), n=("y", "size")).reset_index()
    g[["pred_pct", "meanp_pct", "fish_pct"]] *= 100
    return g.groupby("fov_id")[["pred_pct", "meanp_pct", "fish_pct", "n"]].mean().reset_index()


def calibration_table(d: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(d.p, edges) - 1, 0, bins - 1)
    t = d.assign(bin=b).groupby("bin").agg(p_mean=("p", "mean"), frac_pos=("y", "mean"), n=("y", "size")).reset_index()
    return t


def flag_split_table(d: pd.DataFrame, cells: pd.DataFrame, model: str) -> pd.DataFrame:
    """Main metrics split by blurry, crenated, and clumped vs isolated cells."""
    x = d.merge(cells[["cell_uid", "blurry", "crenated", "clumped"]], on="cell_uid", how="left")
    rows = []
    for flag in ("blurry", "crenated", "clumped"):
        for val in (True, False):
            sub = x[x[flag] == val]
            if sub.empty:
                continue
            rows.append({"model": model, "flag": flag, "value": val, "n": len(sub) / sub.repeat.nunique(),
                         **pooled_metrics(sub)})
    return pd.DataFrame(rows)


def rescore_vs_human(d: pd.DataFrame, consensus: pd.DataFrame, model: str) -> dict:
    """Sensitivity and specificity (Wilson CI) against consensus human labels on audited test cells.

    d: test rows of one model (any label status; uncertain FISH cells included), repeat 0.
    consensus: cell_uid, consensus_label (infected/uninfected only are used).
    """
    x = d[d.repeat == 0].merge(consensus[["cell_uid", "consensus_label"]], on="cell_uid")
    x = x[x.consensus_label.isin(["infected", "uninfected"])]
    x = x.assign(yh=(x.p >= x.t))
    inf, uni = x[x.consensus_label == "infected"], x[x.consensus_label == "uninfected"]
    s = wilson_ci(inf.yh.sum(), len(inf))
    sp = wilson_ci((~uni.yh).sum(), len(uni))
    return {"model": model, "n_infected": len(inf), "n_uninfected": len(uni),
            "sensitivity": s[0], "sens_lo": s[1], "sens_hi": s[2],
            "specificity": sp[0], "spec_lo": sp[1], "spec_hi": sp[2]}


# ------------------------------------------------------------------------------------------
# plots
# ------------------------------------------------------------------------------------------


def plot_curves(d: pd.DataFrame, title: str):
    """ROC and PR curves: pooled out-of-fold (repeat 0) bold, each fold thin, chance dashed."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    r0 = d[d.repeat == d.repeat.min()]
    for _, g in d.groupby(["repeat", "fold"]):
        if g.y.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(g.y, g.p)
        a1.plot(fpr, tpr, color="0.75", lw=0.5)
        pr, rc, _ = precision_recall_curve(g.y, g.p)
        a2.plot(rc, pr, color="0.75", lw=0.5)
    fpr, tpr, _ = roc_curve(r0.y, r0.p)
    a1.plot(fpr, tpr, color="C0", lw=2, label="pooled OOF")
    a1.plot([0, 1], [0, 1], "k--", lw=1)
    pr, rc, _ = precision_recall_curve(r0.y, r0.p)
    a2.plot(rc, pr, color="C0", lw=2)
    a2.axhline(r0.y.mean(), color="k", ls="--", lw=1)
    a1.set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC")
    a2.set(xlabel="sensitivity (recall)", ylabel="precision", title="PR")
    a1.legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_parasitemia(par: pd.DataFrame, title: str):
    """Scatter predicted vs FISH-measured parasitemia (identity line) and a Bland-Altman plot."""
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    mx = max(par.pred_pct.max(), par.fish_pct.max()) * 1.1 + 1
    a1.scatter(par.fish_pct, par.pred_pct)
    a1.plot([0, mx], [0, mx], "k--", lw=1)
    a1.set(xlabel="FISH parasitemia (%)", ylabel="predicted (%)", title="per FOV")
    avg = (par.pred_pct + par.fish_pct) / 2
    diff = par.pred_pct - par.fish_pct
    a2.scatter(avg, diff)
    for v, ls in ((diff.mean(), "-"), (diff.mean() + 1.96 * diff.std(), "--"), (diff.mean() - 1.96 * diff.std(), "--")):
        a2.axhline(v, color="k", ls=ls, lw=1)
    a2.set(xlabel="mean of predicted and FISH (%)", ylabel="predicted - FISH (%)", title="Bland-Altman")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_calibration(cal: pd.DataFrame, title: str):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.plot(cal.p_mean, cal.frac_pos, "o-")
    ax.set(xlabel="predicted p", ylabel="observed infected fraction", title=title)
    return fig

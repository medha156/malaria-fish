"""FISH labels (L1) and DAPI calls (L2): per-fold 2-component GMM with an uncertain band.

The GMM is a labelling tool, not a classifier under test. It is fitted once per CV fold on
cells pooled from that fold's 15 training FOVs (validation FOVs included) and applied
unchanged to the fold's test FOVs. For the lockbox (and X3) one GMM is fitted on all 18 dev
FOVs. All fits use log(1 + score).

Output (long format, one row per cell x repeat x fold):
    cell_uid, fov_id, repeat, fold, role (train/val/test/lockbox/dev_all),
    p_fish, label_fish, p_dapi, call_dapi, y (1/0/NaN), excluded,
    plus optional ablation label columns.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu
from sklearn.mixture import GaussianMixture


FISH_SCORE_COLS = ("fish_score", "fish_score_p95", "fish_score_p99_5", "fish_score_max", "fish_score_tophat")


def normalise_fish_per_fov(cells: pd.DataFrame, cfg: dict, cols=FISH_SCORE_COLS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-FOV FISH brightness correction (user decision, Nov 2026).

    FOVs differ in overall FISH brightness (r2c7's uninfected peak sat on the cutoff). Most
    cells are uninfected (parasitemia ~10 %), so a FOV's median kept-cell score is a typical
    uninfected cell. Each score column is multiplied by factor = ref / FOV median, where ref is
    the median of the FOV medians (one global constant, so scores keep count-like units).
    Label-free and per FOV: uses no labels and no other FOV's cells except through `ref`.

    Returns (cells with normalised columns, raw copies in `<col>_raw` and the main factor in
    `fish_norm_factor`; table of per-FOV medians and factors). Pixel-level FISH comparisons
    (X1, X3) convert a cutoff c back to counts as c / fish_norm_factor of the cell's FOV.
    If cfg labels.fish_norm_per_fov is false, factors are 1.
    """
    out = cells.copy()
    on = cfg["labels"].get("fish_norm_per_fov", False)
    rows = []
    for col in [c for c in cols if c in out]:
        med = out[out.kept].groupby("fov_id")[col].median()
        ref = float(med.median())
        fac = (ref / med) if on else med * 0 + 1.0
        out[f"{col}_raw"] = out[col]
        out[col] = out[col] * out.fov_id.map(fac)
        if col == "fish_score":
            out["fish_norm_factor"] = out.fov_id.map(fac).astype(float)
        rows.append(pd.DataFrame({"score": col, "fov_id": med.index, "median_raw": med.values,
                                  "ref": ref, "factor": fac.values}))
    return out, pd.concat(rows, ignore_index=True)


def logscore(x) -> np.ndarray:
    return np.log1p(np.clip(np.asarray(x, float), 0, None))


@dataclass
class GMMFit:
    """A fitted 2-component GMM on log(1 + score). `hi` is the index of the bright component."""
    means: list
    stds: list
    weights: list
    hi: int
    cutoff_log: float      # p = 0.5 point on the log scale
    cutoff: float          # same, converted back to counts
    bic1: float
    bic2: float
    n: int
    otsu_cutoff: float     # Otsu on the same data (cross-check), counts

    def summary(self) -> dict:
        d = asdict(self)
        lo = 1 - self.hi
        d.update({"mean_lo": self.means[lo], "mean_hi": self.means[self.hi],
                  "std_lo": self.stds[lo], "std_hi": self.stds[self.hi],
                  "weight_hi": self.weights[self.hi], "bic_diff": self.bic1 - self.bic2})
        for k in ("means", "stds", "weights"):
            d.pop(k)
        return d


def otsu_cutoff(scores) -> float:
    """Otsu cutoff on log(1 + score), returned in counts."""
    return float(np.expm1(threshold_otsu(logscore(scores))))


def fit_gmm(scores, random_state: int = 0) -> tuple[GMMFit, GaussianMixture]:
    """Fit GaussianMixture(n_components=2) on log(1 + score); also BIC of 1 component."""
    x = logscore(scores).reshape(-1, 1)
    if len(x) < 10:
        raise ValueError(f"Only {len(x)} cells to fit the GMM.")
    g2 = GaussianMixture(n_components=2, random_state=random_state).fit(x)
    g1 = GaussianMixture(n_components=1, random_state=random_state).fit(x)
    means = g2.means_.ravel()
    stds = np.sqrt(g2.covariances_.ravel())
    hi = int(np.argmax(means))
    grid = np.linspace(means.min(), means.max(), 4001).reshape(-1, 1)
    p = g2.predict_proba(grid)[:, hi]
    cross = np.where(np.diff(np.sign(p - 0.5)) != 0)[0]
    cut_log = float(grid[cross[0], 0]) if len(cross) else float(means.mean())
    fit = GMMFit(means=means.tolist(), stds=stds.tolist(), weights=g2.weights_.tolist(), hi=hi,
                 cutoff_log=cut_log, cutoff=float(np.expm1(cut_log)), bic1=float(g1.bic(x)),
                 bic2=float(g2.bic(x)), n=len(x), otsu_cutoff=otsu_cutoff(scores))
    return fit, g2


def p_bright(model: GaussianMixture, fit: GMMFit, scores) -> np.ndarray:
    """Probability of belonging to the bright component."""
    return model.predict_proba(logscore(scores).reshape(-1, 1))[:, fit.hi]


def call_from_p(p, p_pos: float, p_neg: float) -> np.ndarray:
    """positive if p >= p_pos, negative if p <= p_neg, uncertain otherwise."""
    p = np.asarray(p)
    return np.where(p >= p_pos, "positive", np.where(p <= p_neg, "negative", "uncertain"))


def label_to_y(lab) -> np.ndarray:
    lab = np.asarray(lab)
    return np.where(lab == "positive", 1.0, np.where(lab == "negative", 0.0, np.nan))


def _fold_iter(splits: dict):
    """Yield (repeat, fold, train_fovs, val_fovs, test_fovs) from splits.json."""
    for rep in splits["repeats"]:
        for f in rep["folds"]:
            yield rep["repeat"], f["fold"], f["train"], f["val"], f["test"]


def label_cells(cells: pd.DataFrame, fit_fovs: list, apply_fovs: dict[str, list], cfg: dict,
                score_cols=("fish_score", "dapi_score"), extra: dict | None = None):
    """Fit L1 and L2 on `fit_fovs`, label every cell of `apply_fovs` ({role: fovs}).

    `cells`: kept cells with fov_id, cell_uid, fish_score, dapi_score, bleed_suspect, wbc_suspect.
    `extra`: {column_prefix: score_col} for ablation label schemes (A6/A7), fitted the same way.
    Returns (rows DataFrame, fits dict {name: GMMFit}).
    """
    lc = cfg["labels"]
    fit_set = cells[cells.fov_id.isin(fit_fovs) & ~cells.wbc_suspect]
    fits = {}
    models = {}
    for name, col in (("fish", score_cols[0]), ("dapi", score_cols[1])):
        fits[name], models[name] = fit_gmm(fit_set[col], lc["gmm_random_state"])
    for pre, col in (extra or {}).items():
        fits[pre], models[pre] = fit_gmm(fit_set[col], lc["gmm_random_state"])
    otsu_fish = otsu_cutoff(fit_set[score_cols[0]])
    out = []
    for role, fovs in apply_fovs.items():
        c = cells[cells.fov_id.isin(fovs)]
        if c.empty:
            continue
        r = pd.DataFrame({"cell_uid": c.cell_uid.values, "fov_id": c.fov_id.values, "role": role})
        r["p_fish"] = p_bright(models["fish"], fits["fish"], c[score_cols[0]])
        lab = call_from_p(r.p_fish, lc["p_pos"], lc["p_neg"])
        lab = np.where(c.bleed_suspect.values, "uncertain", lab)          # QC override
        r["label_fish"] = lab
        r["p_dapi"] = p_bright(models["dapi"], fits["dapi"], c[score_cols[1]])
        r["call_dapi"] = call_from_p(r.p_dapi, lc["p_pos"], lc["p_neg"])
        r["y"] = label_to_y(r.label_fish)
        r["excluded"] = c.wbc_suspect.values                               # QC override
        r["label_otsu"] = np.where(c[score_cols[0]].values > otsu_fish, "positive", "negative")  # A1
        for pre, col in (extra or {}).items():
            pp = p_bright(models[pre], fits[pre], c[col])
            lab2 = np.where(c.bleed_suspect.values, "uncertain", call_from_p(pp, lc["p_pos"], lc["p_neg"]))
            r[f"label_{pre}"] = lab2
        out.append(r)
    fits["otsu_fish_cutoff"] = otsu_fish
    return pd.concat(out, ignore_index=True), fits


def make_all_labels(cells: pd.DataFrame, splits: dict, cfg: dict, extra: dict | None = None):
    """L1/L2 labels for every (repeat, fold), plus the all-dev fit (lockbox + X3).

    Returns (labels long DataFrame, fit summary DataFrame).
    Raises ValueError if a fold's validation FOVs hold fewer than splits.min_val_positives
    FISH-positive cells (the doc says: stop and ask the user).
    """
    rows, summ = [], []
    min_pos = cfg["splits"]["min_val_positives"]
    problems = []
    for rep, fold, train, val, test in _fold_iter(splits):
        lab, fits = label_cells(cells, train, {"train": [f for f in train if f not in val], "val": val, "test": test},
                                cfg, extra=extra)
        lab.insert(2, "repeat", rep)
        lab.insert(3, "fold", fold)
        rows.append(lab)
        for name, ft in fits.items():
            if isinstance(ft, GMMFit):
                summ.append({"repeat": rep, "fold": fold, "score": name, **ft.summary()})
        v = lab[(lab.role == "val") & ~lab.excluded]
        npos = int((v.label_fish == "positive").sum())
        if npos < min_pos:
            problems.append(f"repeat {rep} fold {fold}: validation FOVs {val} have {npos} FISH positives (< {min_pos})")
    lab, fits = label_cells(cells, splits["dev"], {"dev_all": splits["dev"], "lockbox": splits["lockbox"]}, cfg, extra=extra)
    lab.insert(2, "repeat", -1)
    lab.insert(3, "fold", -1)
    rows.append(lab)
    for name, ft in fits.items():
        if isinstance(ft, GMMFit):
            summ.append({"repeat": -1, "fold": -1, "score": name, **ft.summary()})
    labels = pd.concat(rows, ignore_index=True)
    summary = pd.DataFrame(summ)
    if problems:
        raise ValueError("STOP AND ASK THE USER (design doc rule): " + "; ".join(problems))
    return labels, summary


def labels_for_final(labels: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """All-dev-fit label rows with roles set for the lockbox models:
    final fitting FOVs -> 'train', final validation FOVs -> 'val', lockbox FOVs -> 'lockbox'."""
    lab = labels[labels.repeat == -1].copy()
    lab.loc[lab.fov_id.isin(splits["final"]["fit"]), "role"] = "train"
    lab.loc[lab.fov_id.isin(splits["final"]["val"]), "role"] = "val"
    return lab


def out_of_fold(labels: pd.DataFrame, repeat: int = 0) -> pd.DataFrame:
    """Each dev cell's labels from the fold where it is a test cell, for one repeat."""
    return labels[(labels.repeat == repeat) & (labels.role == "test")].drop_duplicates("cell_uid")


def cutoffs_by_fold(summary: pd.DataFrame, score: str) -> dict[tuple[int, int], float]:
    """{(repeat, fold): GMM p=0.5 cutoff in counts} for score 'fish' or 'dapi'."""
    s = summary[summary.score == score]
    return {(int(r), int(f)): float(c) for r, f, c in zip(s.repeat, s.fold, s.cutoff)}


def label_report(labels: pd.DataFrame, summary: pd.DataFrame, cells: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """L1/L2 report tables (design doc: Statistics to report, rows L1 and L2).

    Returns {'per_fov': FISH parasitemia, % uncertain, D/F cross-tab per FOV (out-of-fold, repeat 0),
             'stability': mean +- std of cutoffs, component means/stds and BIC across CV folds,
             'crosstab': pooled 2x2 D/F, 'otsu_vs_gmm': agreement % and Cohen's kappa}.
    """
    from sklearn.metrics import cohen_kappa_score

    oof = out_of_fold(labels, 0)
    oof = oof[~oof.excluded]
    g = oof.groupby("fov_id")
    per_fov = pd.DataFrame({
        "n_cells": g.size(),
        "n_pos": g.apply(lambda d: (d.label_fish == "positive").sum()),
        "n_neg": g.apply(lambda d: (d.label_fish == "negative").sum()),
        "n_uncertain": g.apply(lambda d: (d.label_fish == "uncertain").sum()),
        "dapi_pos": g.apply(lambda d: (d.call_dapi == "positive").sum()),
    })
    per_fov["fish_parasitemia_pct"] = 100 * per_fov.n_pos / (per_fov.n_pos + per_fov.n_neg)
    per_fov["uncertain_pct"] = 100 * per_fov.n_uncertain / per_fov.n_cells
    for d in ("positive", "negative"):
        for f in ("positive", "negative"):
            per_fov[f"D{d[0]}F{f[0]}"] = g.apply(lambda x: ((x.call_dapi == d) & (x.label_fish == f)).sum())
    cv = summary[summary.fold > 0]
    stab = cv.groupby("score")[["cutoff", "mean_lo", "mean_hi", "std_lo", "std_hi", "bic1", "bic2", "bic_diff", "otsu_cutoff"]].agg(["mean", "std"])
    stab.columns = ["_".join(c) for c in stab.columns]
    both = oof[(oof.label_fish != "uncertain")]
    ct = pd.crosstab(oof.call_dapi, oof.label_fish)
    agree = (both.label_fish == both.label_otsu).mean()
    kappa = cohen_kappa_score(both.label_fish, both.label_otsu)
    return {"per_fov": per_fov.reset_index(), "stability": stab.reset_index(), "crosstab": ct,
            "otsu_vs_gmm": pd.DataFrame([{"agreement_pct": 100 * agree, "cohen_kappa": kappa, "n": len(both)}])}


def histogram_grid(cells: pd.DataFrame, summary: pd.DataFrame, score: str = "fish_score", fold_key=(0, 1)):
    """Per-FOV histograms of log(1 + score) with the (repeat 0, fold 1) GMM cutoff and Otsu marked."""
    import matplotlib.pyplot as plt

    name = "fish" if score.startswith("fish") else "dapi"
    s = summary[(summary.score == name) & (summary.repeat == fold_key[0]) & (summary.fold == fold_key[1])].iloc[0]
    fovs = sorted(cells.fov_id.unique())
    n = len(fovs)
    ncol = 6
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.6, nrow * 2), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    bins = np.linspace(logscore(cells[score]).min(), logscore(cells[score]).max(), 40)
    for ax, fov in zip(axes, fovs):
        ax.hist(logscore(cells.loc[cells.fov_id == fov, score]), bins=bins, color="0.5")
        ax.axvline(s.cutoff_log, color="C3", lw=1, label="GMM p=0.5")
        ax.axvline(np.log1p(s.otsu_cutoff), color="C0", lw=1, ls="--", label="Otsu")
        ax.set_title(fov, fontsize=8)
    for ax in axes[n:]:
        ax.axis("off")
    axes[0].legend(fontsize=6)
    fig.suptitle(f"log(1 + {score}) per FOV; cutoffs from repeat {fold_key[0]} fold {fold_key[1]}", fontsize=9)
    fig.tight_layout()
    return fig

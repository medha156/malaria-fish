"""Feature baselines B0-B6 (design doc: Feature baselines).

Per fold: fit on the 13 fitting FOVs (train minus the 2 validation FOVs), hyperparameters by
inner StratifiedGroupKFold(5) on those 13 FOVs (PR-AUC), threshold t on the 2 validation FOVs,
predictions on the test FOVs. B0 uses the L2 GMM probability p_dapi as its score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .evaluate import choose_threshold
from .features import design_matrix, feature_groups, feature_sets, fold_key

MODELS = {"B0": "threshold", "B1": "lr", "B2": "rf", "B3": "lr", "B4": "rf", "B5": "lr", "B6": "rf"}


def _estimator(kind: str, cfg: dict, seed: int):
    b = cfg["baselines"]
    if kind == "lr":
        pipe = Pipeline([("scale", StandardScaler()),
                         ("lr", LogisticRegression(penalty="l2", class_weight="balanced", max_iter=5000))])
        return pipe, {"lr__C": b["lr_C"]}
    rf = RandomForestClassifier(n_estimators=b["rf_n_estimators"], min_samples_leaf=b["rf_min_samples_leaf"],
                                class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    return rf, {"max_features": b["rf_max_features"]}


def _rows(labels: pd.DataFrame, fovs, roles, label_col: str):
    x = labels[labels.fov_id.isin(fovs) & labels.role.isin(roles)].copy()
    x["y_train"] = np.where(x[label_col] == "positive", 1.0, np.where(x[label_col] == "negative", 0.0, np.nan))
    return x


def permutation_importance_groups(model, X: pd.DataFrame, y: np.ndarray, groups: dict[str, list[str]],
                                  n_repeats: int, seed: int) -> dict[str, float]:
    """Drop in PR-AUC when all columns of a feature group are shuffled together (same row permutation)."""
    rng = np.random.default_rng(seed)
    base = average_precision_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for g, cols in groups.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].values[perm]
            drops.append(base - average_precision_score(y, model.predict_proba(Xp)[:, 1]))
        out[g] = float(np.mean(drops))
    return out


def run_fold(model_id: str, labels: pd.DataFrame, base: pd.DataFrame, fold_feats: pd.DataFrame,
             repeat: int, fold: int, fit_fovs, val_fovs, test_fovs, cfg: dict,
             label_col: str = "label_fish", test_role: str = "test"):
    """Train one baseline on one fold. Returns (predictions DataFrame, info dict).

    labels: rows of the label table for this (repeat, fold) only.
    info: chosen hyperparameters, t, LR coefficients or RF group importances.
    """
    seed = cfg["seed"] + max(repeat, 0)   # final models (repeat=-1) use the base seed
    fit = _rows(labels, fit_fovs, ["train"], label_col)
    fit = fit[~fit.excluded & fit.y_train.notna()]
    val = _rows(labels, val_fovs, ["val"], label_col)
    val = val[~val.excluded & val.y_train.notna()]
    test = _rows(labels, test_fovs, [test_role], label_col)
    info = {"model": model_id, "repeat": repeat, "fold": fold, "n_fit": len(fit), "n_fit_pos": int(fit.y_train.sum())}
    if model_id == "B0":
        p_val, p_test = val.p_dapi.values, test.p_dapi.values
    else:
        cols = feature_sets(cfg)[model_id]
        X = design_matrix(base, fold_feats, fold_key(repeat, fold))[cols]
        est, grid = _estimator(MODELS[model_id], cfg, seed)
        inner = StratifiedGroupKFold(n_splits=cfg["baselines"]["inner_splits"], shuffle=True, random_state=seed)
        gs = GridSearchCV(est, grid, scoring="average_precision", cv=inner, n_jobs=1, refit=True)
        gs.fit(X.loc[fit.cell_uid], fit.y_train.values.astype(int), groups=fit.fov_id.values)
        info["best_params"] = gs.best_params_
        model = gs.best_estimator_
        p_val = model.predict_proba(X.loc[val.cell_uid])[:, 1]
        p_test = model.predict_proba(X.loc[test.cell_uid])[:, 1]
        if MODELS[model_id] == "lr":
            info["coef"] = dict(zip(cols, model.named_steps["lr"].coef_.ravel()))
        else:
            tst = test[~test.excluded & test[label_col].isin(["positive", "negative"])]
            if tst.y_train.nunique() == 2:
                grp = {g: [c for c in cs if c in cols] for g, cs in feature_groups(cfg).items()}
                info["perm_importance"] = permutation_importance_groups(
                    model, X.loc[tst.cell_uid], tst.y_train.values.astype(int), grp, cfg["baselines"]["perm_repeats"], seed)
    t = choose_threshold(val.y_train.values, p_val, cfg["eval"]["target_sensitivity"])
    info["t"] = t
    cols_out = ["cell_uid", "fov_id", "label_fish", "excluded", "y_train"]
    pv = val[cols_out].assign(role="val", p=p_val)
    pt = test[cols_out].assign(role=test_role, p=p_test)
    preds = pd.concat([pv, pt], ignore_index=True).assign(model=model_id, repeat=repeat, fold=fold, seed=seed, t=t)
    return preds, info


def run_all(model_ids, labels: pd.DataFrame, base: pd.DataFrame, fold_feats: pd.DataFrame, splits: dict,
            cfg: dict, label_col: str = "label_fish", model_suffix: str = "", verbose: bool = True):
    """Run baselines over every (repeat, fold). Returns (predictions, info list)."""
    from .splits import iter_folds

    preds, infos = [], []
    for rep, fold, fit, val, test in iter_folds(splits):
        lab = labels[(labels.repeat == rep) & (labels.fold == fold)]
        for mid in model_ids:
            p, info = run_fold(mid, lab, base, fold_feats, rep, fold, fit, val, test, cfg, label_col)
            p["model"] = mid + model_suffix
            info["model"] = mid + model_suffix
            preds.append(p)
            infos.append(info)
        if verbose:
            print(f"repeat {rep} fold {fold}: done {model_ids}")
    return pd.concat(preds, ignore_index=True), infos


def run_final(model_ids, labels: pd.DataFrame, base: pd.DataFrame, fold_feats: pd.DataFrame, splits: dict, cfg: dict):
    """Lockbox: fit on the 16 final fitting FOVs (all-dev labels), t on the 2 final validation FOVs,
    predict the lockbox FOVs. Run only in notebook 09."""
    from .labels import labels_for_final

    lab = labels_for_final(labels, splits)
    fin = splits["final"]
    preds, infos = [], []
    for mid in model_ids:
        p, info = run_fold(mid, lab, base, fold_feats, -1, -1, fin["fit"], fin["val"], splits["lockbox"], cfg,
                           test_role="lockbox")
        preds.append(p)
        infos.append(info)
    return pd.concat(preds, ignore_index=True), infos


def coef_table(infos: list[dict]) -> pd.DataFrame:
    rows = [{"model": i["model"], "repeat": i["repeat"], "fold": i["fold"], "feature": k, "coef": v}
            for i in infos if "coef" in i for k, v in i["coef"].items()]
    return pd.DataFrame(rows)


def importance_table(infos: list[dict]) -> pd.DataFrame:
    rows = [{"model": i["model"], "repeat": i["repeat"], "fold": i["fold"], "group": k, "drop_pr_auc": v}
            for i in infos if "perm_importance" in i for k, v in i["perm_importance"].items()]
    return pd.DataFrame(rows)


def plot_group_bars(tab: pd.DataFrame, value: str, group_col: str, title: str):
    """Bar chart of mean +- std across folds per model and feature (group)."""
    import matplotlib.pyplot as plt

    agg = tab.groupby(["model", group_col])[value].agg(["mean", "std"]).reset_index()
    models = sorted(agg.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), max(3, 0.18 * agg[group_col].nunique() + 1)), squeeze=False)
    for ax, m in zip(axes[0], models):
        a = agg[agg.model == m].sort_values("mean")
        ax.barh(a[group_col], a["mean"], xerr=a["std"], color="C0")
        ax.set_title(m)
        ax.tick_params(axis="y", labelsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    return fig

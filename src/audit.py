"""L3 label audit: sample, consensus, agreement (kappa) and FISH label error bars.

Audit labels are never used to train any model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .utils import weighted_wilson, wilson_ci

CLASSES = ["infected", "uninfected", "wbc_or_nucleated", "extracellular_dna_overlap", "segmentation_error", "unsure"]
STRATA = ["discordant", "uncertain", "fish_pos", "rest"]


def assign_strata(oof: pd.DataFrame) -> pd.Series:
    """Mutually exclusive strata, assigned in order discordant -> uncertain -> fish_pos -> rest.

    oof: out-of-fold labels (repeat 0) of every kept dev cell, with call_dapi and label_fish.
    """
    clear = oof.call_dapi.isin(["positive", "negative"]) & oof.label_fish.isin(["positive", "negative"])
    disc = clear & (oof.call_dapi != oof.label_fish)
    s = np.where(disc, "discordant",
                 np.where(oof.label_fish == "uncertain", "uncertain",
                          np.where(oof.label_fish == "positive", "fish_pos", "rest")))
    return pd.Series(s, index=oof.index, name="stratum")


def _even_across_fovs(d: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """Round-robin over FOVs (each shuffled) until n cells are taken."""
    pools = {f: g.sample(frac=1, random_state=int(rng.integers(1 << 31))) for f, g in d.groupby("fov_id")}
    take, i = [], 0
    while len(take) < n and any(len(p) > i for p in pools.values()):
        for p in pools.values():
            if len(p) > i and len(take) < n:
                take.append(p.iloc[i])
        i += 1
    return pd.DataFrame(take)


def _stratified_by_fov(d: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """Proportional allocation per FOV (largest remainder), random within FOV."""
    if n >= len(d):
        return d
    share = d.fov_id.value_counts() / len(d) * n
    alloc = np.floor(share).astype(int)
    rem = (share - alloc).sort_values(ascending=False)
    for f in rem.index[: n - alloc.sum()]:
        alloc[f] += 1
    parts = [d[d.fov_id == f].sample(k, random_state=int(rng.integers(1 << 31))) for f, k in alloc.items() if k > 0]
    return pd.concat(parts)


def _proportional_pick(d: pd.DataFrame, n: int, by: str, rng) -> pd.DataFrame:
    """Pick n rows with the same mix of `by` as d (largest remainder)."""
    share = d[by].value_counts() / len(d) * n
    alloc = np.floor(share).astype(int)
    for k in (share - alloc).sort_values(ascending=False).index[: n - alloc.sum()]:
        alloc[k] += 1
    return pd.concat([d[d[by] == k].sample(v, random_state=int(rng.integers(1 << 31))) for k, v in alloc.items() if v > 0])


def make_audit_sample(oof: pd.DataFrame, p: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build audit_sample.csv (design doc L3a).

    oof: out-of-fold (repeat 0) label rows of every kept dev cell (lockbox FOVs must already be
    excluded; excluded/wbc cells included). p: the audit parameters (N_*, LABELLERS, SEED).
    Returns (sample, strata population table).
    """
    rng = np.random.default_rng(p["SEED"])
    pop = oof.copy()
    pop["stratum"] = assign_strata(pop)
    A, B = p["LABELLERS"]
    picks = []
    d = pop[pop.stratum == "discordant"]
    n_disc = min(len(d), p["N_DISCORDANT_MAX"])
    picks.append(_even_across_fovs(d, n_disc, rng) if len(d) > n_disc else d)
    shortfall = p["N_DISCORDANT_MAX"] - n_disc
    for st, n in (("uncertain", p["N_UNCERTAIN"]), ("fish_pos", p["N_FISH_POS"])):
        d = pop[pop.stratum == st]
        if len(d) < n:
            print(f"WARNING: stratum {st} has only {len(d)} cells (target {n}); taking all")
        picks.append(d.sample(min(n, len(d)), random_state=int(rng.integers(1 << 31))))
    d = pop[pop.stratum == "rest"]
    picks.append(_stratified_by_fov(d, p["N_REST"] + shortfall, rng))
    s = pd.concat(picks)[["cell_uid", "fov_id", "stratum"]].reset_index(drop=True)
    s["cell_id"] = s.cell_uid.str.rsplit("_", n=1).str[1].astype(int)
    popshare = pop.stratum.value_counts(normalize=True)
    sampshare = s.stratum.value_counts(normalize=True)
    s["weight"] = s.stratum.map(popshare / sampshare)
    # shared set, proportional to strata; the rest split A/B with the same mix
    shared = _proportional_pick(s, min(p["N_SHARED"], len(s)), "stratum", rng)
    s["assigned_to"] = ""
    s.loc[shared.index, "assigned_to"] = "both"
    # alternate A/B through the strata one after another (shuffled within each stratum), so both
    # people get the same stratum mix (+-1) and exactly equal totals
    order = pd.concat([g.sample(frac=1, random_state=int(rng.integers(1 << 31)))
                       for _, g in s[s.assigned_to == ""].groupby("stratum")]).index
    s.loc[order[0::2], "assigned_to"] = A
    s.loc[order[1::2], "assigned_to"] = B
    half = p["N_REPEAT"] // 2
    for lab in (A, B):
        mine = s[s.assigned_to.isin([lab, "both"])]
        order = rng.permutation(len(mine))
        s[f"order_{lab}"] = -1
        s.loc[mine.index, f"order_{lab}"] = order
        rep = list(rng.choice(s.index[s.assigned_to == "both"], size=min(half, (s.assigned_to == "both").sum()), replace=False))
        own = s.index[s.assigned_to == lab]
        rep += list(rng.choice(own, size=min(p["N_REPEAT"] - len(rep), len(own)), replace=False))
        s[f"repeat_{lab}"] = s.index.isin(rep)
    cols = ["cell_uid", "fov_id", "cell_id", "stratum", "weight", "assigned_to"] + \
           [f"order_{x}" for x in (A, B)] + [f"repeat_{x}" for x in (A, B)]
    popt = pop.stratum.value_counts().rename("n_population").to_frame()
    popt["n_sample"] = s.stratum.value_counts()
    popt["weight"] = popshare / sampshare
    return s[cols], popt.reset_index()


# ------------------------------------------------------------------------------------------
# labels files -> agreement and consensus
# ------------------------------------------------------------------------------------------


def latest_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the last row per cell (the tool appends a row per click; Back + relabel overrides)."""
    return df.sort_values("timestamp_utc").drop_duplicates("cell_uid", keep="last")


def kappa_ci(a, b, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Cohen's kappa with a 95% bootstrap CI over cells."""
    a, b = np.asarray(a), np.asarray(b)
    k = cohen_kappa_score(a, b, labels=CLASSES)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i]) | set(b[i])) > 1:
            boots.append(cohen_kappa_score(a[i], b[i], labels=CLASSES))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return float(k), float(lo), float(hi)


def inter_rater(la: pd.DataFrame, lb: pd.DataFrame, sample: pd.DataFrame, n_boot: int = 2000):
    """kappa A vs B on the shared set (round 1, before consensus) and the 6x6 confusion table."""
    shared = sample[sample.assigned_to == "both"].cell_uid
    m = latest_labels(la)[["cell_uid", "label"]].merge(latest_labels(lb)[["cell_uid", "label"]], on="cell_uid", suffixes=("_A", "_B"))
    m = m[m.cell_uid.isin(shared)]
    k = kappa_ci(m.label_A, m.label_B, n_boot)
    conf = pd.crosstab(pd.Categorical(m.label_A, CLASSES), pd.Categorical(m.label_B, CLASSES), dropna=False)
    conf.index.name, conf.columns.name = "A", "B"
    return {"kappa": k[0], "lo": k[1], "hi": k[2], "n": len(m)}, conf, m


def intra_rater(r1: pd.DataFrame, r2: pd.DataFrame, n_boot: int = 2000) -> dict:
    m = latest_labels(r1)[["cell_uid", "label"]].merge(latest_labels(r2)[["cell_uid", "label"]], on="cell_uid", suffixes=("_1", "_2"))
    k = kappa_ci(m.label_1, m.label_2, n_boot)
    return {"kappa": k[0], "lo": k[1], "hi": k[2], "n": len(m)}


def build_consensus(sample: pd.DataFrame, la: pd.DataFrame, lb: pd.DataFrame, review: pd.DataFrame | None,
                    labellers=("A", "B")) -> pd.DataFrame:
    """audit_consensus.csv: shared cells -> agreed label or the review decision; single-labelled
    cells -> that person's round-1 label. Round-2 labels are never used here."""
    A, B = labellers
    la, lb = latest_labels(la).set_index("cell_uid"), latest_labels(lb).set_index("cell_uid")
    rev = review.set_index("cell_uid") if review is not None and len(review) else pd.DataFrame()
    rows = []
    for _, s in sample.iterrows():
        u = s.cell_uid
        a = la.label.get(u)
        b = lb.label.get(u)
        if s.assigned_to == "both":
            if a is not None and a == b:
                lab, src, reason = a, "agreed", ""
            elif u in rev.index:
                lab, src, reason = rev.loc[u, "consensus_label"], "review", rev.loc[u, "reason"]
            else:
                lab, src, reason = None, "pending_review", ""
        else:
            lab = a if s.assigned_to == A else b
            src, reason = f"single_{s.assigned_to}", ""
        rows.append({"cell_uid": u, "fov_id": s.fov_id, "stratum": s.stratum, "weight": s.weight,
                     "assigned_to": s.assigned_to, f"label_{A}": a, f"label_{B}": b,
                     "consensus_label": lab, "source": src, "reason": reason})
    return pd.DataFrame(rows)


def disagreements(consensus: pd.DataFrame) -> pd.DataFrame:
    return consensus[consensus.source.isin(["pending_review", "review"])]


# ------------------------------------------------------------------------------------------
# error bars (L3d)
# ------------------------------------------------------------------------------------------


def fish_error_tables(consensus: pd.DataFrame, oof: pd.DataFrame, ci_halfwidth_max: float = 0.10) -> dict[str, pd.DataFrame]:
    """FISH label sensitivity/specificity vs consensus (weighted, Wilson CI on effective n),
    error per stratum (unweighted), uncertain-band content, hand-class counts, and the audit size rule.
    `unsure` consensus cells are excluded from error rates and counted separately.
    """
    x = consensus.merge(oof[["cell_uid", "label_fish", "call_dapi"]], on="cell_uid", how="left")
    x = x[x.consensus_label.notna()]
    inf, uni = x[x.consensus_label == "infected"], x[x.consensus_label == "uninfected"]
    sens = weighted_wilson(inf.label_fish == "positive", inf.weight)
    spec = weighted_wilson(uni.label_fish == "negative", uni.weight)
    main = pd.DataFrame([
        {"quantity": "FISH sensitivity", "value": sens[0], "lo": sens[1], "hi": sens[2], "n": len(inf), "n_eff": sens[3]},
        {"quantity": "FISH specificity", "value": spec[0], "lo": spec[1], "hi": spec[2], "n": len(uni), "n_eff": spec[3]},
    ])
    main["halfwidth"] = (main.hi - main.lo) / 2
    main["add_50_cells_each"] = main.halfwidth > ci_halfwidth_max
    rows = []
    for st, g in x[x.consensus_label.isin(["infected", "uninfected"])].groupby("stratum"):
        wrong = ((g.consensus_label == "infected") & (g.label_fish != "positive")) | \
                ((g.consensus_label == "uninfected") & (g.label_fish != "negative"))
        p, lo, hi = wilson_ci(wrong.sum(), len(g))
        rows.append({"stratum": st, "n": len(g), "fish_label_error": p, "lo": lo, "hi": hi})
    per_stratum = pd.DataFrame(rows)
    unc = x[x.label_fish == "uncertain"].consensus_label.value_counts().rename("n").reset_index()
    classes = x.consensus_label.value_counts().rename("n").reindex(CLASSES, fill_value=0).reset_index()
    return {"main": main, "per_stratum": per_stratum, "uncertain_content": unc, "class_counts": classes}

"""X2: DAPI-FISH disagreements vs the human consensus label (design doc: DAPI-FISH disagreements).

For discordant cells (call_dapi != label_fish, neither uncertain) with a consensus label of
infected/uninfected, each method's call is compared with the human label:
    DAPI call, FISH label, B2, B6, C2 (seed-averaged), C4 (repeat 0 test predictions, p >= t).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import wilson_ci

METHODS = ["DAPI call", "FISH label", "B2", "B6", "C2", "C4"]


def discordant_table(oof: pd.DataFrame, consensus: pd.DataFrame, preds: dict[str, pd.DataFrame],
                     label_col: str = "consensus_label") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (agreement table, other-class counts, per-cell table).

    oof: repeat-0 out-of-fold labels; consensus: cell_uid + label_col;
    preds: {model: test rows of repeat 0 with p, t} for B2, B6, C2, C4.
    """
    x = oof[["cell_uid", "fov_id", "call_dapi", "label_fish"]].merge(consensus[["cell_uid", label_col]], on="cell_uid")
    clear = x.call_dapi.isin(["positive", "negative"]) & x.label_fish.isin(["positive", "negative"])
    x = x[clear & (x.call_dapi != x.label_fish)].copy()
    x["category"] = np.where(x.call_dapi == "positive", "D+F-", "D-F+")
    others = x[~x[label_col].isin(["infected", "uninfected"])].groupby(["category", label_col]).size().rename("n").reset_index()
    x = x[x[label_col].isin(["infected", "uninfected"])]
    x["human_infected"] = x[label_col] == "infected"
    x["DAPI call"] = x.call_dapi == "positive"
    x["FISH label"] = x.label_fish == "positive"
    for m, p in preds.items():
        q = p[(p.repeat == 0) & (p.role == "test")].drop_duplicates("cell_uid").set_index("cell_uid")
        x[m] = x.cell_uid.map(q.p >= q.t)
        x[f"p_{m}"] = x.cell_uid.map(q.p)
    rows = []
    for m in [mm for mm in METHODS if mm in x]:
        row = {"method": m}
        for cat in ("D+F-", "D-F+"):
            g = x[(x.category == cat) & x[m].notna()]
            agree = (g[m].astype(bool) == g.human_infected).sum()
            p, lo, hi = wilson_ci(agree, len(g))
            row.update({f"{cat} agree": p, f"{cat} lo": lo, f"{cat} hi": hi, f"{cat} n": len(g)})
        rows.append(row)
    return pd.DataFrame(rows), others, x


def per_labeller_tables(oof, consensus, preds, labellers=("A", "B")) -> dict[str, pd.DataFrame]:
    """Sensitivity check: the same table using labeller A only and B only on the shared discordant cells."""
    shared = consensus[consensus.assigned_to == "both"]
    out = {}
    for lab in labellers:
        c = shared[["cell_uid", f"label_{lab}"]].rename(columns={f"label_{lab}": "consensus_label"})
        out[lab] = discordant_table(oof, c, preds)[0]
    return out


def conclusion_flips(table_a: pd.DataFrame, table_b: pd.DataFrame, method: str = "C2", ref: str = "FISH label") -> bool:
    """True if 'method beats FISH on D+F- cells' differs between labellers (RQ5 then inconclusive)."""
    def beats(t):
        t = t.set_index("method")
        return t.loc[method, "D+F- agree"] > t.loc[ref, "D+F- agree"]
    try:
        return beats(table_a) != beats(table_b)
    except KeyError:
        return False


def example_tiles_figure(cells: pd.DataFrame, tiles: dict, lim: dict, per_cat: int = 4, seed: int = 0):
    """3-5 example cells per category x human label: BF, DAPI, FISH and the C2 probability."""
    import matplotlib.pyplot as plt

    from .label_tool import _scale

    rng = np.random.default_rng(seed)
    groups = [(c, h) for c in ("D+F-", "D-F+") for h in (True, False)]
    picks = []
    for c, h in groups:
        g = cells[(cells.category == c) & (cells.human_infected == h) & cells.cell_uid.isin(tiles)]
        if len(g):
            picks.append(((c, h), g.sample(min(per_cat, len(g)), random_state=int(rng.integers(1 << 31)))))
    nrow = sum(len(g) for _, g in picks)
    fig, axes = plt.subplots(max(nrow, 1), 3, figsize=(6, 2 * max(nrow, 1)), squeeze=False)
    r = 0
    for (c, h), g in picks:
        for _, row in g.iterrows():
            t = tiles[row.cell_uid]
            ims = [np.dstack([_scale(t["bf"], *lim["bf"])] * 3), _scale(t["dapi"], *lim["dapi"]), _scale(t["fish"], *lim["fish"])]
            for j, (im, cm) in enumerate(zip(ims, [None, "Blues_r", "Reds_r"])):
                axes[r, j].imshow(im, cmap=cm)
                axes[r, j].axis("off")
            pc2 = row.get("p_C2", np.nan)
            axes[r, 0].set_title(f"{c}, human {'infected' if h else 'uninfected'}, C2 p={pc2:.2f}", fontsize=7, loc="left")
            r += 1
    fig.tight_layout()
    return fig

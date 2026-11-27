"""Audit sample on a toy table: stratum sizes, shared and repeat sets, and weights."""
import numpy as np
import pandas as pd
import pytest

from src import audit


@pytest.fixture
def toy_oof():
    rng = np.random.default_rng(1)
    n = 3000
    fish = rng.choice(["positive", "negative", "uncertain"], n, p=[0.1, 0.85, 0.05])
    dapi = np.where(rng.random(n) < 0.9, np.where(fish == "positive", "positive", "negative"),
                    rng.choice(["positive", "negative", "uncertain"], n))
    return pd.DataFrame({"cell_uid": [f"r{i % 18}c1_{i}" for i in range(n)], "fov_id": [f"r{i % 18}c1" for i in range(n)],
                         "label_fish": fish, "call_dapi": dapi})


@pytest.fixture
def params():
    return {"N_DISCORDANT_MAX": 150, "N_UNCERTAIN": 50, "N_REST": 75, "N_FISH_POS": 25, "N_SHARED": 60,
            "N_REPEAT": 30, "LABELLERS": ["A", "B"], "SEED": 0}


def test_sample_structure(toy_oof, params):
    s, pop = audit.make_audit_sample(toy_oof, params)
    assert len(s) == 300 and s.cell_uid.is_unique
    n_disc = (audit.assign_strata(toy_oof) == "discordant").sum()
    vc = s.stratum.value_counts()
    assert vc["discordant"] == min(150, n_disc)
    assert vc["uncertain"] == 50 and vc["fish_pos"] == 25
    assert vc["rest"] == 75 + (150 - min(150, n_disc))
    assert (s.assigned_to == "both").sum() == 60
    assert (s.assigned_to == "A").sum() == 120 and (s.assigned_to == "B").sum() == 120
    for lab in ("A", "B"):
        rep = s[s[f"repeat_{lab}"]]
        assert len(rep) == 30
        assert (rep.assigned_to == "both").sum() == 15 and (rep.assigned_to == lab).sum() == 15
        mine = s[s.assigned_to.isin([lab, "both"])]
        assert sorted(mine[f"order_{lab}"]) == list(range(180))


def test_strata_exclusive_and_weights(toy_oof, params):
    st = audit.assign_strata(toy_oof)
    assert st.isin(audit.STRATA).all()
    s, pop = audit.make_audit_sample(toy_oof, params)
    # weights convert sample shares back to population shares
    w = s.groupby("stratum").weight.sum() / len(s)
    popshare = st.value_counts(normalize=True)
    for k in w.index:
        assert w[k] == pytest.approx(popshare[k])
    # discordant definition
    d = toy_oof[st == "discordant"]
    assert (d.call_dapi != d.label_fish).all() and not d.label_fish.eq("uncertain").any()


def test_shortfall_goes_to_rest(params):
    n = 1000
    oof = pd.DataFrame({"cell_uid": [f"f{i % 10}_{i}" for i in range(n)], "fov_id": [f"f{i % 10}" for i in range(n)],
                        "label_fish": ["positive"] * 100 + ["negative"] * 850 + ["uncertain"] * 50,
                        "call_dapi": ["positive"] * 100 + ["negative"] * 840 + ["positive"] * 10 + ["negative"] * 50})
    s, _ = audit.make_audit_sample(oof, params)
    assert (s.stratum == "discordant").sum() == 10
    assert (s.stratum == "rest").sum() == 75 + 140


def test_kappa_and_consensus(toy_oof, params):
    s, _ = audit.make_audit_sample(toy_oof, params)
    ts = "2026-01-01T00:00:00+00:00"
    la = pd.DataFrame({"cell_uid": s[s.assigned_to.isin(["A", "both"])].cell_uid, "label": "uninfected", "timestamp_utc": ts})
    lb = pd.DataFrame({"cell_uid": s[s.assigned_to.isin(["B", "both"])].cell_uid, "label": "uninfected", "timestamp_utc": ts})
    lb.iloc[:5, 1] = "infected"
    k, conf, m = audit.inter_rater(la, lb, s, n_boot=50)
    assert k["n"] == 60 and conf.values.sum() == 60
    c = audit.build_consensus(s, la, lb, None)
    assert (c.source == "pending_review").sum() == (m.label_A != m.label_B).sum()

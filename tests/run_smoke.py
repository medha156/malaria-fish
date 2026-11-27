"""End-to-end smoke test: execute notebooks 00-09 locally on a mock dataset with tiny settings.

    python tests/run_smoke.py <mock_data_dir> <out_root>

Uses tests/config.smoke.yaml (2 epochs, 2 folds, few trees). The two labellers and the
consensus review are SIMULATED from the FISH labels with random noise, only to exercise the
code paths of notebooks 06-09. Nothing produced here is a result.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def run_nb(name: str, overrides: str = "", out_dir: Path | None = None) -> None:
    nb = nbformat.read(REPO / "notebooks" / f"{name}.ipynb", as_version=4)
    params = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and c.source.startswith("# --- 2. Parameters"))
    nb.cells[params].source += "\n# smoke-test overrides\n" + overrides
    t0 = time.time()
    client = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(REPO / "notebooks")}})
    try:
        client.execute()
    finally:
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            nbformat.write(nb, out_dir / f"{name}{'_' + str(abs(hash(overrides)) % 1000) if overrides else ''}.ipynb")
    print(f"OK {name} ({time.time() - t0:.0f} s)", flush=True)


def simulate_labels(out_root: Path, noise: float = 0.1) -> None:
    """Fake round-1/round-2 labels for A and B, and fake review decisions. SIMULATION ONLY."""
    from src import audit, labels, outputs

    audit_dir = out_root / "05_audit"
    sample = pd.read_csv(audit_dir / "audit_sample.csv")
    lab = pd.read_parquet(outputs.resolve_input("02_labels_splits", "latest", out_root) / "cells.parquet")
    oof = labels.out_of_fold(lab, 0).set_index("cell_uid")
    truth = oof.label_fish.map({"positive": "infected", "negative": "uninfected", "uncertain": "unsure"})
    rng = np.random.default_rng(0)
    for who in ("A", "B"):
        for rnd, ts in ((1, "2026-01-01T00:00:00+00:00"), (2, "2026-01-03T00:00:00+00:00")):
            mine = sample[sample.assigned_to.isin([who, "both"])]
            if rnd == 2:
                mine = mine[mine[f"repeat_{who}"]]
            lab_ = [rng.choice(audit.CLASSES) if rng.random() < noise else truth[u] for u in mine.cell_uid]
            pd.DataFrame({"cell_uid": mine.cell_uid, "labeller": who, "round": rnd, "label": lab_, "stage": "", "note": "",
                          "timestamp_utc": ts, "seconds_on_cell": 5.0}).to_csv(audit_dir / f"labels_{who}_round{rnd}.csv", index=False)
    la, lb = pd.read_csv(audit_dir / "labels_A_round1.csv"), pd.read_csv(audit_dir / "labels_B_round1.csv")
    cons = audit.build_consensus(sample, la, lb, None)
    pend = cons[cons.source == "pending_review"]
    pd.DataFrame({"cell_uid": pend.cell_uid, "consensus_label": [truth[u] for u in pend.cell_uid], "reason": "simulated",
                  "timestamp_utc": "2026-01-04T00:00:00+00:00"}).to_csv(audit_dir / "review_decisions.csv", index=False)
    print(f"simulated labels: {len(sample)} cells, {len(pend)} disagreements", flush=True)


STEPS = [
    ("00_setup_check", "RUN_TESTS = False"),
    ("01_preprocess_qc", ""),
    ("02_labels_splits", "RUN_ABLATIONS = True"),
    ("03_baselines", "RUN_ABLATIONS = True"),
    ("04_cnn_train", 'STAGE = "all"\nRUN_ABLATIONS = True'),
    ("08_evaluate_report", ""),
    ("05_audit_labelling", 'MODE = "build"\nOVERWRITE_SAMPLE = True'),
    ("simulate_labels", None),
    ("05_audit_labelling", 'MODE = "label"'),
    ("06_audit_analysis", "RUN_ABLATIONS = True"),
    ("07_gradcam_spatial", "RUN_ABLATIONS = True"),
    ("08_evaluate_report", 'PASS = "final"'),
    ("09_lockbox", "CONFIRM_FROZEN = True"),
]


def main(data: str, out: str, start: int = 0) -> None:
    """start: index into STEPS to resume from (earlier outputs in `out` are reused)."""
    out_root = Path(out)
    os.environ.update({"MF_DATA_PATH": data, "MF_OUT_ROOT": str(out_root), "MF_REPO": str(REPO),
                       "MF_CONFIG_OVERRIDE": str(REPO / "tests" / "config.smoke.yaml"), "MF_ALLOW_CPU": "1",
                       "MPLBACKEND": "Agg"})
    executed = out_root / "_executed"
    t0 = time.time()
    for i, (name, ov) in enumerate(STEPS):
        if i < start:
            continue
        print(f"[step {i}]", flush=True)
        if ov is None:
            simulate_labels(out_root)
        else:
            run_nb(name, ov, executed)
    print(f"smoke test passed in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)

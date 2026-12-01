"""Generate notebooks 00-09 from the cell definitions below.

    python notebooks/build_notebooks.py

Edit this file (not the .ipynb files) when the notebook structure changes, then regenerate.
Every notebook follows the structure required by the design doc: title, "1. Setup",
"2. Parameters - edit me", numbered sections, "Save outputs", "Push to GitHub".
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------------------
# shared cells
# ----------------------------------------------------------------------------------------

SETUP = r'''# --- 1. Setup: rerun at the start of every session ---
USER = "medha156"                   # repo owner
GIT_NAME = "<your name>"            # each teammate sets their own
GIT_EMAIL = "<your email>"
# Parent folder that holds one subfolder per FOV (e.g. .../20261111_Pfal_FISH_r3c5/)
DATA_PATH = "/content/drive/MyDrive/cs279/FISH + DAPI Co-stains 11 2026/20261111_Pfal_FISH_nighthawk_90X_decon"
OUT_DRIVE_ROOT = "/content/drive/MyDrive/cs279/malaria-fish-outputs"
STEP = "__STEP__"                   # this notebook's name without .ipynb
RESUME = __RESUME__                 # "latest" continues the last run of this notebook (after a disconnect); None = new run

import os, sys, importlib
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive, userdata
    drive.mount('/content/drive')
    token = userdata.get('GITHUB_TOKEN')            # Colab secret; never print it
    if not os.path.exists('/content/repo'):
        !git clone -q https://{token}@github.com/{USER}/malaria-fish.git /content/repo
    else:
        !git -C /content/repo pull -q --rebase
    %cd /content/repo
    sys.path.insert(0, '/content/repo')             # makes `import src...` work
    !git config user.name "{GIT_NAME}" && git config user.email "{GIT_EMAIL}"
    !pip install -q -r requirements.txt
    REPO = '/content/repo'
else:  # local run (smoke tests only): paths come from environment variables
    DATA_PATH, OUT_DRIVE_ROOT = os.environ["MF_DATA_PATH"], os.environ["MF_OUT_ROOT"]
    REPO = os.environ.get("MF_REPO", os.path.abspath(".."))
    os.chdir(REPO); sys.path.insert(0, REPO)

import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from src import utils, outputs__IMPORTS__
for _m in (utils, outputs__IMPORTS__):
    importlib.reload(_m)
CFG = utils.load_config('config.yaml', os.environ.get("MF_CONFIG_OVERRIDE"))
RUN = outputs.start_run(step=STEP, out_drive_root=OUT_DRIVE_ROOT, repo_root=REPO, seed=CFG['seed'], resume=RESUME)
utils.set_seed(CFG['seed'])'''

SAVE_MD = "## Save outputs\nWrites `run_info.json`, mirrors small files into `outputs/<step>/<RUN_ID>/` in the repo, lists large Drive-only files in `drive_manifest.csv`, and points `latest.txt` at this run."
SAVE = '''# --- Save outputs ---
outputs.finish_run()'''

PUSH_MD = "## Push to GitHub\nRun **Push 1** to commit this run's small outputs and the code; run **Push 2** to commit this notebook (press **Ctrl+S** first)."
PUSH1 = r'''# --- Push 1: outputs and code ---
COMMIT_MSG = f"{STEP}: run {RUN.run_id}"    # edit if you like
if IN_COLAB:
    %cd /content/repo
    !git pull --rebase -q
    !git add "outputs/{STEP}/{RUN.run_id}" src tests config.yaml requirements.txt __EXTRA_ADD__
    !git status --short
    !git commit -m "{COMMIT_MSG}"
    !git push
else:
    print("local run: not pushing")'''
PUSH2 = r'''# --- Push 2: this notebook ---
# Press Ctrl+S before running this cell. Outputs are cleared on the copy (figures are already saved as PNGs).
NB_NAME = "__STEP__.ipynb"
NB_SRC = f"/content/drive/MyDrive/Colab Notebooks/{NB_NAME}"
if IN_COLAB:
    %cd /content/repo
    !git pull --rebase -q
    !cp "{NB_SRC}" "notebooks/{NB_NAME}"
    !jupyter nbconvert --clear-output --inplace "notebooks/{NB_NAME}"
    !git add "notebooks/{NB_NAME}"
    !git commit -m "update {NB_NAME}"
    !git push
else:
    print("local run: not pushing")'''

GPU_CHECK = '''# --- GPU check ---
import torch
assert torch.cuda.is_available() or os.environ.get("MF_ALLOW_CPU"), \\
    "No GPU. Switch the runtime: Runtime > Change runtime type > T4 GPU, then rerun from the top."
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")'''


def title(name, purpose, exps, inputs, outs, runtime, est):
    return (f"# {name}\n\n**Purpose:** {purpose}\n\n**Experiments / research questions:** {exps}\n\n"
            f"**Inputs:** {inputs}\n\n**Outputs:** {outs}\n\n**Runtime:** {runtime}. **Estimated run time:** {est}.\n\n"
            "Run the cells top to bottom. Only the *2. Parameters* cell is edited by hand.")


def build(step, title_md, params, sections, imports="", resume="None", extra_add=""):
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(title_md),
             nbf.v4.new_markdown_cell("## 1. Setup\nMounts Drive, clones/updates the repo, installs requirements, loads `config.yaml` and starts a run folder."),
             nbf.v4.new_code_cell(SETUP.replace("__STEP__", step).replace("__RESUME__", resume)
                                  .replace("__IMPORTS__", (", " + imports) if imports else "")),
             nbf.v4.new_markdown_cell("## 2. Parameters — edit me\nEvery user-settable value is here. Nothing else in the notebook is edited by hand."),
             nbf.v4.new_code_cell("# --- 2. Parameters ---\n" + params.strip())]
    for kind, text in sections:
        cells.append(nbf.v4.new_markdown_cell(text.strip()) if kind == "md" else nbf.v4.new_code_cell(text.strip()))
    cells += [nbf.v4.new_markdown_cell(SAVE_MD), nbf.v4.new_code_cell(SAVE),
              nbf.v4.new_markdown_cell(PUSH_MD), nbf.v4.new_code_cell(PUSH1.replace("__EXTRA_ADD__", extra_add)),
              nbf.v4.new_code_cell(PUSH2.replace("__STEP__", step))]
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                      "accelerator": "GPU" if step.startswith(("04", "07", "09")) else None}
    if nb["metadata"]["accelerator"] is None:
        del nb["metadata"]["accelerator"]
    nbf.write(nb, HERE / f"{step}.ipynb")
    print("wrote", step)


M, C = "md", "code"

# ----------------------------------------------------------------------------------------
# 00 setup check
# ----------------------------------------------------------------------------------------
build("00_setup_check",
      title("00 · Setup check", "Discover the FOVs by file name, check that every FOV has all four files at 1608 × 1608 and no duplicate DAPI files, write `fov_manifest.csv`, and run the unit tests.",
            "— (plan step 1)", "raw TIFFs in `DATA_PATH`", "`fov_manifest.csv`, `test_results.txt`, `versions.json` (and `versions.txt` in the repo root)", "CPU", "≈ 2 min"),
      '''
EXPECTED_N_FOVS = 21     # the dataset has 21 FOVs; the check fails if a different number is found
RUN_TESTS = True         # run the unit tests in tests/
''',
      [(M, "## 3. Discover FOVs\nFOV ids come from folder names; files are matched by their channel suffix (the token before it, e.g. `010` or `r3c5`, is ignored). The check fails loudly if a FOV misses a file, has two files for one channel, has a wrong image size, or duplicates another FOV's DAPI file (MD5)."),
       (C, '''# --- 3.1 Check FOVs and write the manifest ---
# batch_id = 1 for every FOV (one slide, one culture, one day; user-confirmed).
from src import io
man = io.check_fovs(DATA_PATH, expected_n=EXPECTED_N_FOVS, image_size=CFG["image_size"], prefix=CFG["data"]["folder_prefix"],
                    exclude=CFG["data"].get("exclude_fovs", []))
outputs.save_table(man, "fov_manifest.csv")
print(man[["fov_id", "dapi_file"]].to_string(index=False))
assert len(man) == EXPECTED_N_FOVS'''),
       (M, "## 4. Unit tests\nRuns `tests/` (FOV leakage, file discovery, outputs, audit sampling, metrics and CNN shapes)."),
       (C, '''# --- 4.1 Run the unit tests ---
# Fails the notebook if any test fails; the full log is saved as test_results.txt on Drive.
import subprocess
if RUN_TESTS:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], capture_output=True, text=True, cwd=REPO)
    RUN.path("test_results.txt").write_text(r.stdout + r.stderr)
    print(r.stdout[-2500:])
    assert r.returncode == 0, "Unit tests failed; see the log above."'''),
       (C, '''# --- 4.2 Record package versions ---
info = outputs._versions()
outputs.save_json(info, "versions.json")
Path(REPO, "versions.txt").write_text("\\n".join(f"{k}=={v}" for k, v in info.items()) + "\\n")
print(info)'''),
       ], extra_add="versions.txt")

# ----------------------------------------------------------------------------------------
# 01 preprocess + QC
# ----------------------------------------------------------------------------------------
build("01_preprocess_qc",
      title("01 · Preprocessing and segmentation QC", "Registration check, background subtraction, BF normalisation, per-cell region properties and QC flags, spot-check grids.",
            "supports every experiment (plan step 2)", "raw TIFFs; `fov_manifest.csv` (00)",
            "`preprocessed/<fov>.npz` (Drive only), `cells_qc.parquet`, `qc_report.csv`, `spotcheck/<fov>.png`, `registration_check/<fov>.png`",
            "CPU (high-RAM)", "≈ 10–15 min for 21 FOVs"),
      '''
INPUT_RUNS = {"00_setup_check": "latest"}
FOVS = None                    # None = every FOV in the manifest; or a list such as ["r3c7"]
REGISTRATION_CHECK_FOVS = 3    # how many FOVs get a by-eye registration figure (doc: 3); FOVs with a DAPI-FISH estimate > fish_shift_review_px always get one
''',
      [(M, "## 3. Load the manifest"),
       (C, '''# --- 3.1 Resolve inputs ---
INP = outputs.resolve_inputs(INPUT_RUNS)
man = pd.read_csv(INP["00_setup_check"] / "fov_manifest.csv")
fov_list = FOVS or man.fov_id.tolist()
print(len(fov_list), "FOVs:", fov_list)
assert len(fov_list) > 0'''),
       (M, '''## 4. Preprocess and compute QC flags, one FOV at a time
For each FOV: DAPI↔FISH shift and BF↔fluorescence offset (mask vs FISH autofluorescence), both **logged only, never applied** (the estimates are unreliable; FOVs with a DAPI↔FISH estimate > 3 px get a registration figure to check by eye), background = median outside masks dilated 10 px (subtracted from DAPI and FISH, clipped at 0), BF divided by its background median. Then region properties and QC flags (edge / merged / small → dropped; `wbc_suspect`, `crenated`, `clumped` → flagged). Only one FOV is held in memory at a time.'''),
       (C, '''# --- 4.1 Preprocess + QC per FOV ---
from src import io, preprocess, segment_qc
recs, tabs = [], []
for i, fov in enumerate(fov_list):
    raw = io.load_fov(DATA_PATH, fov)
    stab = preprocess.background_stability(raw["dapi"], raw["labels"])      # Open parameter check: stable at 5-20 px?
    arr, rec = preprocess.preprocess_fov(raw, CFG)
    outputs.save_array(f"preprocessed/{fov}", **arr)
    df, frec = segment_qc.cell_geometry_and_qc(arr, fov, CFG)
    if i < REGISTRATION_CHECK_FOVS or rec["shift_fish_review"]:
        fig = preprocess.registration_figure(arr, fov); outputs.save_fig(fig, f"registration_check/{fov}.png", dpi=110); plt.close(fig)
    recs.append({**rec, **frec, **{f"bg_dapi_raw_dil{k}px": v for k, v in stab.items()}})
    tabs.append(df)
    print(f"{fov}: {len(df)} cells, {int(df.kept.sum())} kept | DAPI-FISH estimate {rec['shift_fish_px']:.1f} px (logged"
          f"{'; CHECK registration_check/' + fov + '.png' if rec['shift_fish_review'] else ''}) | BF-fluor offset {rec['shift_bf_fluor_px']:.1f} px (logged)")
    del raw, arr
cells = pd.concat(tabs, ignore_index=True)
assert cells.cell_uid.is_unique'''),
       (C, '''# --- 4.2 Global blur flag ---
# Lowest 5 % of BF Laplacian variance over all kept cells of all FOVs. Label-free (see Leakage audit).
cells["blurry"], blur_cut = segment_qc.flag_blurry(cells.lapvar, cells.kept, CFG["qc"]["blur_pct"])
outputs.save_table(cells, "cells_qc.parquet")
print(f"blur cutoff (Laplacian variance) = {blur_cut:.3g}; blurry cells: {int(cells.blurry.sum())}")
print(cells[["kept", "edge", "merged", "small", "wbc_suspect", "crenated", "blurry", "clumped"]].sum().to_string())'''),
       (M, "## 5. Spot-check grids\nOne PNG per FOV: 30 random kept cells plus every flagged cell (BF + outline | DAPI | FISH)."),
       (C, '''# --- 5.1 Spot-check grids ---
for fov in fov_list:
    arr = dict(np.load(RUN.path(f"preprocessed/{fov}.npz")))
    fig = segment_qc.spotcheck_figure(arr, cells[cells.fov_id == fov], fov, CFG["qc"]["spotcheck_n_random"], CFG["seed"])
    outputs.save_fig(fig, f"spotcheck/{fov}.png", dpi=100); plt.close(fig)
print("grids saved to", RUN.drive_dir / "spotcheck")'''),
       (M, "## 6. QC report"),
       (C, '''# --- 6.1 Counts per flag per FOV ---
g = cells.groupby("fov_id")
rep = pd.DataFrame({"n_cells": g.size(), "n_kept": g.kept.sum(), "n_edge": g.edge.sum(), "n_merged": g.merged.sum(),
                    "n_small": g.small.sum(), "n_wbc_suspect": g.wbc_suspect.sum(), "n_crenated": g.crenated.sum(),
                    "n_blurry": g.blurry.sum(), "n_clumped": g.clumped.sum()}).reset_index()
rep = rep.merge(pd.DataFrame(recs), on="fov_id")
rep["mask_error_pct"] = np.nan          # filled in by hand (manual step below)
outputs.save_table(rep, "qc_report.csv")
print(rep[["fov_id", "n_cells", "n_kept", "n_edge", "n_merged", "n_small", "n_wbc_suspect", "n_crenated", "n_blurry",
           "bg_dapi", "bg_fish", "shift_fish_px", "shift_fish_review", "shift_bf_fluor_px", "extracell_dna_components"]].to_string(index=False))'''),
       (M, f'''## ✋ MANUAL STEP — review the spot-check grids
1. Open every PNG in `<run folder>/spotcheck/` on Drive (the path is printed above) and count clearly wrong masks.
2. Open `qc_report.csv` in the **same Drive run folder** and fill in `mask_error_pct` (wrong masks ÷ cells shown × 100) for each FOV. Save it as CSV.
3. A FOV above {10} % is **not** fixed by hand: it stays in the main run and `08_evaluate_report` reports results with and without it.
4. Look at `registration_check/*.png`: blue (DAPI) and red (FISH) spots must sit inside the yellow outlines. This includes every FOV with `shift_fish_review = True` in `qc_report.csv`. FISH is never shifted: if a FOV's red spots are clearly displaced from their cells, stop and report it.
5. If a QC threshold looks wrong, change it in `config.yaml` **now** (before any model is trained) and rerun this notebook.'''),
       ])

# ----------------------------------------------------------------------------------------
# 02 labels + splits
# ----------------------------------------------------------------------------------------
build("02_labels_splits",
      title("02 · Scores, splits and labels", "Per-cell `fish_score` / `dapi_score` / `rim_fraction` / `bleed_suspect`; lockbox + 6-fold × 3-repeat grouped CV (`splits.json`); per-fold GMM labels L1 (FISH) and L2 (DAPI).",
            "L1, L2 (RQ1, RQ5); A1/A6/A7 label variants (plan step 3)", "`cells_qc.parquet`, `preprocessed/*.npz` (01)",
            "`cells_qc.parquet` (with scores), `splits.json`, `cells.parquet` (labels, long format), `label_fits.csv`, L1/L2 summary tables, histogram grids",
            "CPU", "≈ 5 min"),
      '''
INPUT_RUNS = {"01_preprocess_qc": "latest"}
RUN_ABLATIONS = False    # report A6 (score percentile) and A7 (top-hat background) label counts
# The ablation scores/labels are always computed (they are cheap); this switch only adds the report tables.
''',
      [(M, "## 3. Scores per cell\n`fish_score` / `dapi_score` = 99th percentile inside the measurement mask (cell mask dilated 2 px, neighbours excluded). `rim_fraction` = share of bright FISH pixels from the 2 px ring. `bleed_suspect` = brightest FISH pixel ≤ 3 px from another mask whose `fish_score` is ≥ 2× higher. All FISH scores are then **normalised per FOV**: multiplied by (median of FOV medians) / (this FOV's median kept-cell score), so every FOV's uninfected peak lines up; raw values stay in `<score>_raw`, factors in `fish_norm_factors.csv`."),
       (C, '''# --- 3.1 Compute scores (kept cells) ---
from src import segment_qc, splits, labels
INP = outputs.resolve_inputs(INPUT_RUNS)
cells = pd.read_parquet(INP["01_preprocess_qc"] / "cells_qc.parquet")
scs = []
for fov in sorted(cells.fov_id.unique()):
    arr = dict(np.load(INP["01_preprocess_qc"] / f"preprocessed/{fov}.npz"))
    th = segment_qc.tophat_background(arr["fish"], CFG["ablations"]["a7_tophat_radius_px"])   # A7 variant
    scs.append(segment_qc.cell_scores(arr, cells[cells.fov_id == fov], CFG, fish_tophat=th))
sc = pd.concat(scs, ignore_index=True)
cells = cells.merge(sc, on="cell_uid", how="left")
# Per-FOV FISH brightness correction (config labels.fish_norm_per_fov): score x ref / FOV median
cells, FISH_NORM = labels.normalise_fish_per_fov(cells, CFG)
outputs.save_table(FISH_NORM, "fish_norm_factors.csv")
print(FISH_NORM[FISH_NORM.score == "fish_score"].round(3).to_string(index=False))
outputs.save_table(cells, "cells_qc.parquet")
kept = cells[cells.kept].copy()
print(kept[["fish_score", "fish_score_raw", "dapi_score", "rim_fraction"]].describe().round(1).to_string())
print("bleed_suspect:", int(kept.bleed_suspect.sum()), "| rim_fraction > 0.5 (audit pool):", int(kept.rim_audit.sum()))
assert kept.fish_score.notna().all()'''),
       (M, "## 4. Lockbox and CV splits\nLockbox: rank the 21 FOVs by provisional Otsu parasitemia, take one FOV per third (seed 0). Dev CV: `StratifiedGroupKFold(6, shuffle)` grouped by FOV, repeats with seeds 0, 1, 2. Validation: 2 of the 15 training FOVs per fold (seed `1000·repeat + fold`)."),
       (C, '''# --- 4.1 Make splits.json and run the leakage test ---
import subprocess
SPLITS = splits.make_splits(kept, CFG)
outputs.save_json(SPLITS, "splits.json")
print("lockbox:", SPLITS["lockbox"], "| final validation FOVs:", SPLITS["final"]["val"])
for f in SPLITS["repeats"][0]["folds"]:
    print(f"repeat 0 fold {f['fold']}: test {f['test']} val {f['val']}")
splits.check_leakage(SPLITS)
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_no_fov_leakage.py"], capture_output=True, text=True, cwd=REPO)
print(r.stdout[-300:]); assert r.returncode == 0, "leakage test failed"'''),
       (M, "## 5. Labels L1 (FISH) and L2 (DAPI)\nPer fold, a 2-component GMM on log(1 + score) is fitted on the 15 training FOVs and applied to its test FOVs: positive if p ≥ 0.9, negative if ≤ 0.1, uncertain otherwise; `bleed_suspect` → uncertain; `wbc_suspect` → `excluded`. A separate fit on all 18 dev FOVs labels the lockbox and feeds X3."),
       (C, '''# --- 5.1 Fit and apply the per-fold GMMs ---
EXTRA = {"fish_p95": "fish_score_p95", "fish_p99_5": "fish_score_p99_5", "fish_max": "fish_score_max",
         "fish_tophat": "fish_score_tophat"}                     # A6 / A7 label schemes
try:
    LAB, FITS = labels.make_all_labels(kept, SPLITS, CFG, extra=EXTRA)
except ValueError as e:
    print("\\n" + str(e)); raise
outputs.save_table(LAB, "cells.parquet")
outputs.save_table(FITS, "label_fits.csv")
oof = labels.out_of_fold(LAB, 0)
print(oof.label_fish.value_counts().to_string())
print(f"uncertain: {100 * (oof.label_fish == 'uncertain').mean():.1f} % (should be < 10 %)")'''),
       (C, '''# --- 5.2 L1/L2 summary tables and histogram grids ---
REP = labels.label_report(LAB, FITS, kept)
for k, v in REP.items():
    outputs.save_table(v.reset_index() if k == "crosstab" else v, f"L1L2_{k}.csv")
print(REP["stability"].round(3).to_string()); print(REP["otsu_vs_gmm"].round(3).to_string()); print(REP["crosstab"])
for s in ("fish_score", "dapi_score"):
    fig = labels.histogram_grid(kept, FITS, s); outputs.save_fig(fig, f"histograms_{s}.png", dpi=110); plt.close(fig)
bic = FITS[(FITS.fold > 0) & (FITS.score == "fish")].bic_diff
print(f"FISH BIC(1) - BIC(2): min {bic.min():.0f} (> {CFG['labels']['bic_min_diff']} = clearly two groups)")'''),
       (M, "## ✋ MANUAL STEP — check the per-FOV histograms\nOpen `histograms_fish_score.png`. If one FOV's histogram is clearly shifted relative to the others or the cutoff, **stop and report it** before modelling."),
       (M, "## 6. Ablation label tables (optional: A1, A6, A7)"),
       (C, '''# --- 6.1 Label counts per scheme vs the default L1 labels (out-of-fold, repeat 0) ---
if RUN_ABLATIONS:
    rows = []
    for col in ["label_fish", "label_otsu", "label_fish_p95", "label_fish_p99_5", "label_fish_max", "label_fish_tophat"]:
        vc = oof[~oof.excluded][col].value_counts()
        both = oof[(oof.label_fish != "uncertain") & (oof[col] != "uncertain")]
        rows.append({"scheme": col, **vc.to_dict(), "agree_with_default_pct": 100 * (both[col] == both.label_fish).mean()})
    abl = pd.DataFrame(rows).fillna(0)
    outputs.save_table(abl, "ablation_label_counts.csv"); print(abl.round(1).to_string(index=False))
else:
    print("RUN_ABLATIONS = False: skipped")'''),
       ])

# ----------------------------------------------------------------------------------------
# 03 baselines
# ----------------------------------------------------------------------------------------
build("03_baselines",
      title("03 · Features and baselines B0–B6", "Handcrafted features; B0 (DAPI GMM probability), LR and RF on shape + BF / DAPI / BF + DAPI features; out-of-fold predictions, coefficients and permutation importance.",
            "B0–B6 (RQ2, RQ3, RQ4); A6 for B2 (plan step 4)", "`cells_qc.parquet`, `splits.json`, `cells.parquet`, `label_fits.csv` (02); `preprocessed/*.npz` (01)",
            "`features.parquet`, `features_fold.parquet`, `preds_baselines.parquet`, coefficient and importance tables and charts", "CPU", "≈ 30–60 min (RFs dominate)"),
      '''
INPUT_RUNS = {"01_preprocess_qc": "latest", "02_labels_splits": "latest"}
MODELS = ["B0", "B1", "B2", "B3", "B4", "B5", "B6"]
RUN_ABLATIONS = False    # A6: B2 retrained on labels from fish_score p95 / p99.5 / max
''',
      [(M, "## 3. Load inputs"),
       (C, '''# --- 3.1 Load cells, splits and labels ---
from src import features, classic, evaluate, labels
import json
INP = outputs.resolve_inputs(INPUT_RUNS)
cells = pd.read_parquet(INP["02_labels_splits"] / "cells_qc.parquet")
SPLITS = json.loads((INP["02_labels_splits"] / "splits.json").read_text())
LAB = pd.read_parquet(INP["02_labels_splits"] / "cells.parquet")
FITS = pd.read_csv(INP["02_labels_splits"] / "label_fits.csv")
kept = cells[cells.kept]
print(len(kept), "kept cells;", LAB.groupby(["repeat", "fold"]).ngroups, "label sets")'''),
       (M, "## 4. Features\nShape (Cellpose mask), BF intensity/texture (Cellpose mask), DAPI (measurement mask). DAPI-positive area and spot count use each fold's own L2 cutoff, so they are stored per fold (`features_fold.parquet`). FISH never enters a feature."),
       (C, '''# --- 4.1 Compute features per FOV ---
dapi_cuts = {features.fold_key(r, f): c for (r, f), c in labels.cutoffs_by_fold(FITS, "dapi").items()}
bases, folds = [], []
for fov in sorted(kept.fov_id.unique()):
    arr = dict(np.load(INP["01_preprocess_qc"] / f"preprocessed/{fov}.npz"))
    b, f = features.fov_features(arr, kept[kept.fov_id == fov], CFG, dapi_cuts)
    bases.append(b); folds.append(f)
BASE, FF = pd.concat(bases, ignore_index=True), pd.concat(folds, ignore_index=True)
outputs.save_table(BASE, "features.parquet"); outputs.save_table(FF, "features_fold.parquet")
print(BASE.shape, FF.shape); assert BASE.cell_uid.is_unique and not BASE.drop(columns="cell_uid").isna().any().any()'''),
       (M, "## 5. Run B0–B6 on every fold\nFit on the 13 fitting FOVs (inner grouped 5-fold CV picks C or `max_features` on PR-AUC), choose t on the 2 validation FOVs (sensitivity ≥ 0.90, best specificity), predict the 3 test FOVs."),
       (C, '''# --- 5.1 Train and predict ---
with utils.timer("baselines"):
    PREDS, INFOS = classic.run_all(MODELS, LAB, BASE, FF, SPLITS, CFG)
outputs.save_table(PREDS, "preds_baselines.parquet")
hp = pd.DataFrame([{k: v for k, v in i.items() if k in ("model", "repeat", "fold", "t", "n_fit", "n_fit_pos")} | {"best_params": str(i.get("best_params", ""))} for i in INFOS])
outputs.save_table(hp, "baseline_runs.csv")
for m in MODELS:
    d = evaluate.scored(PREDS[PREDS.model == m])
    print(m, {k: round(v, 3) for k, v in evaluate.pooled_metrics(d).items() if k in ("pr_auc", "roc_auc", "sensitivity", "specificity")})'''),
       (C, '''# --- 5.2 LR coefficients and RF permutation importance ---
coef, imp = classic.coef_table(INFOS), classic.importance_table(INFOS)
outputs.save_table(coef, "lr_coefficients.csv"); outputs.save_table(imp, "rf_permutation_importance.csv")
if len(coef):
    fig = classic.plot_group_bars(coef, "coef", "feature", "LR standardised coefficients (mean ± std over folds)")
    outputs.save_fig(fig, "lr_coefficients.png"); plt.close(fig)
if len(imp):
    fig = classic.plot_group_bars(imp, "drop_pr_auc", "group", "RF permutation importance per feature group (drop in PR-AUC)")
    outputs.save_fig(fig, "rf_importance.png"); plt.close(fig)
    print(imp.groupby(["model", "group"]).drop_pr_auc.agg(["mean", "std"]).round(4).to_string())'''),
       (M, "## 6. Ablation A6 (optional)"),
       (C, '''# --- 6.1 A6: B2 on labels from other score percentiles ---
if RUN_ABLATIONS:
    a6 = []
    for v in ("p95", "p99_5", "max"):
        p, _ = classic.run_all(["B2"], LAB, BASE, FF, SPLITS, CFG, label_col=f"label_fish_{v}", model_suffix=f"_A6_{v}", verbose=False)
        a6.append(p)
    A6 = pd.concat(a6, ignore_index=True)
    outputs.save_table(A6, "preds_baselines_A6.parquet")
    for m, g in A6.groupby("model"):
        print(m, "vs own labels:", round(evaluate.pooled_metrics(evaluate.scored(g.assign(label_fish=np.where(g.y_train == 1, "positive", np.where(g.y_train == 0, "negative", "uncertain")))))["pr_auc"], 3),
              "| vs default labels:", round(evaluate.pooled_metrics(evaluate.scored(g))["pr_auc"], 3))
else:
    print("RUN_ABLATIONS = False: skipped")'''),
       ])

# ----------------------------------------------------------------------------------------
# 04 CNN training
# ----------------------------------------------------------------------------------------
build("04_cnn_train",
      title("04 · CNN training C1–C5", "Masked 96 px crops; ResNet-18 (modified stem) and the small CNN; per-fold training with early stopping, checkpoints every epoch and resume after disconnects.",
            "C1–C5 (RQ2, RQ3, RQ4); ablations A1–A6, A10 (plan step 5)", "`preprocessed/*.npz`, `cells_qc.parquet` (01–02); `splits.json`, `cells.parquet` (02)",
            "`crops/<fov>.npz`, `cnn/<exp>/<fold>_s<seed>/` (checkpoints, history, predictions), `preds_cnn.parquet`, `cnn_runs.csv`, learning curves",
            "**GPU (T4)**", "core plan 126 runs ≈ 4–8.5 GPU-hours over several sessions; first run ≈ 3 min"),
      '''
INPUT_RUNS = {"01_preprocess_qc": "latest", "02_labels_splits": "latest"}
STAGE = "first"     # "first" = only C2, repeat 0, fold 1, seed 0 (plan step 5.2: inspect curves first); "all" = everything below
EXPERIMENTS_TO_RUN = ["C2", "C1", "C3", "C4", "C5"]   # C2: 3 seeds; others: seed 0 (config cnn.seeds_*)
RUN_ABLATIONS = False
ABLATIONS = ["A1", "A6_p95", "A6_p99_5", "A6_max", "A3", "A10", "A2", "A4", "A5"]   # most informative first
LOCAL_CROPS = "/content/local/crops"    # crops are copied here: much faster than reading from Drive
''',
      [(M, "## 3. GPU and inputs"),
       (C, GPU_CHECK),
       (C, '''# --- 3.2 Load inputs ---
from src import crops, cnn, splits, labels
import json, shutil, time
INP = outputs.resolve_inputs(INPUT_RUNS)
cells = pd.read_parquet(INP["02_labels_splits"] / "cells_qc.parquet")
SPLITS = json.loads((INP["02_labels_splits"] / "splits.json").read_text())
LAB = pd.read_parquet(INP["02_labels_splits"] / "cells.parquet")
kept = cells[cells.kept]
print(len(kept), "kept cells")'''),
       (M, "## 4. Build masked crops\n96 × 96 px at native resolution, centred on the mask centroid; pixels outside the measurement mask (2 px dilation, neighbours excluded) set to background (BF 1.0, fluorescence 0). Built once per FOV (skipped if present); per-fold z-scoring happens during training."),
       (C, '''# --- 4.1 Crops per FOV ---
paths = []
for fov in sorted(kept.fov_id.unique()):
    p = RUN.path(f"crops/{fov}.npz")
    if not p.exists():
        arr = dict(np.load(INP["01_preprocess_qc"] / f"preprocessed/{fov}.npz"))
        np.savez_compressed(p, **crops.fov_crops(arr, kept[kept.fov_id == fov], CFG))
    paths.append(p)
if IN_COLAB:
    os.makedirs(LOCAL_CROPS, exist_ok=True)
    local = []
    for p in paths:
        q = Path(LOCAL_CROPS) / p.name
        if not q.exists(): shutil.copy(p, q)
        local.append(q)
    paths = local
STORE = crops.CropStore(paths)
print(len(STORE.uids), "crops in memory"); assert set(kept.cell_uid) <= set(STORE.uids)'''),
       (M, "## 5. First run: C2, repeat 0, fold 1, seed 0\nInspect the learning curves before training everything (plan step 5.2). If the best epoch is within 3 of the ceiling, raise `max_epochs` in `config.yaml` and note it."),
       (C, '''# --- 5.1 Train the first run ---
def fold_args(rep, fold):
    f = next(x for x in SPLITS["repeats"][rep]["folds"] if x["fold"] == fold)
    lab = LAB[(LAB.repeat == rep) & (LAB.fold == fold)]
    return lab, [x for x in f["train"] if x not in f["val"]], f["val"], f["test"]
lab, fit, val, test = fold_args(0, 1)
t0 = time.time()
cnn.train_run("C2", STORE, lab, cells, 0, 1, fit, val, test, 0, CFG, cnn.run_dir_for(RUN.drive_dir, "C2", 0, 1, 0), device=DEVICE)
print(f"first run: {(time.time() - t0) / 60:.1f} min (0 if it was already finished)")
h = pd.read_csv(cnn.run_dir_for(RUN.drive_dir, "C2", 0, 1, 0) / "history.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5))
a.plot(h.epoch, h.train_loss, label="train"); a.plot(h.epoch, h.val_loss, label="val"); a.set_title("loss"); a.legend()
b.plot(h.epoch, h.val_pr_auc); b.set_title("validation PR-AUC")
outputs.save_fig(fig, "curves_C2_r0f1s0.png"); plt.show()
print(f"seconds per epoch ≈ {h.seconds.mean():.0f}; best epoch {int(h.val_pr_auc.idxmax())} of {len(h)}")'''),
       (M, "## 6. All runs (STAGE = \"all\")\nEvery experiment × seed × (repeat, fold). Finished runs are skipped; an interrupted run resumes from its last epoch. After a disconnect: rerun from the top with `RESUME = \"latest\"` in the setup cell."),
       (C, '''# --- 6.1 Train everything ---
if STAGE == "all":
    exps = EXPERIMENTS_TO_RUN + (ABLATIONS if RUN_ABLATIONS else [])
    jobs = [(e, s, r, k) for e in exps for s in cnn.seeds_for(e, CFG)
            for r, k, *_ in splits.iter_folds(SPLITS, CFG["cnn"]["repeats"], CFG["cnn"]["folds"])]
    todo = [j for j in jobs if not (cnn.run_dir_for(RUN.drive_dir, j[0], j[2], j[3], j[1]) / "done.json").exists()]
    print(f"{len(jobs)} runs planned, {len(todo)} still to do")
    t_start, n_done = time.time(), 0
    for e, s, r, k in todo:
        lab, fit, val, test = fold_args(r, k)
        cnn.train_run(e, STORE, lab, cells, r, k, fit, val, test, s, CFG, cnn.run_dir_for(RUN.drive_dir, e, r, k, s), device=DEVICE, verbose=False)
        n_done += 1
        per = (time.time() - t_start) / n_done
        print(f"done {e} r{r}f{k}s{s} | {n_done}/{len(todo)} | {per / 60:.1f} min/run | ETA {per * (len(todo) - n_done) / 3600:.1f} h")
else:
    print('STAGE = "first": set STAGE = "all" after checking the curves')'''),
       (M, "## 7. Collect predictions\nC2: seed-averaged predictions (model `C2`, t re-chosen on the averaged validation probabilities) plus per-seed rows `C2_seed<k>`."),
       (C, '''# --- 7.1 Gather finished runs ---
preds, runs = [], []
for done in sorted((RUN.drive_dir / "cnn").glob("*/*/done.json")):
    info = json.loads(done.read_text()); runs.append(info)
    p = pd.read_parquet(done.parent / "preds.parquet")
    if info["repeat"] >= 0: preds.append(p)
RUNS = pd.DataFrame(runs)
outputs.save_table(RUNS.drop(columns=["norm"], errors="ignore"), "cnn_runs.csv")
if preds:
    P = pd.concat(preds, ignore_index=True)
    out = [P[~P.model.isin([e for e in cnn.EXPERIMENTS if cnn.EXPERIMENTS[e].get("main")])]]
    for e in [e for e in P.model.unique() if cnn.EXPERIMENTS[e].get("main")]:
        q = P[P.model == e]
        out.append(q.assign(model=e + "_seed" + q.seed.astype(str)))
        if q.seed.nunique() > 1:
            out.append(cnn.combine_seeds(q, e, CFG["eval"]["target_sensitivity"]))
        else:
            out.append(q.copy())
    PREDS = pd.concat(out, ignore_index=True)
    outputs.save_table(PREDS, "preds_cnn.parquet")
    print(PREDS.groupby("model")[["repeat", "fold"]].nunique().to_string())
    print(RUNS.groupby("exp")[["best_epoch", "epochs_run", "seconds_total"]].mean().round(1).to_string())
    near = RUNS[RUNS.near_ceiling]
    if len(near): print(f"WARNING: {len(near)} runs had their best epoch within 3 of the ceiling; consider raising max_epochs")
    tm = RUNS.groupby("exp").seconds_total.mean() / 60
    print("minutes per run:", tm.round(1).to_dict())'''),
       ], imports="", resume='"latest"')

# ----------------------------------------------------------------------------------------
# 05 audit labelling
# ----------------------------------------------------------------------------------------
build("05_audit_labelling",
      title("05 · Label audit: sample and labelling tool", "Section 3 builds the 300-cell audit sample and its display tiles **once**. Section 4 is the labelling tool each labeller runs with their own code.",
            "L3a, L3b (RQ1, RQ5) (plan steps 7–9)", "`cells_qc.parquet`, `splits.json`, `cells.parquet` (02); `preprocessed/*.npz` (01)",
            "`05_audit/audit_sample.csv`, `05_audit/audit_tiles.npz`, `05_audit/labels_<A|B>_round<1|2>.csv` (fixed Drive folder shared by both labellers)",
            "CPU", "build ≈ 5 min; labelling ≈ 1.5–2 h per person per round 1"),
      '''
MODE = "label"           # "build" = L3a: make audit_sample.csv + tiles (run ONCE, by one person); "label" = L3b
LABELLER = "A"           # each person sets their own code: "A" (Medha) or "B" (teammate)
ROUND = 1                # 2 = the repeat set; allowed only >= 24 h after your last round-1 label
FORCE_ROUND2 = False     # override the 24 h check (not recommended)
INPUT_RUNS = {"01_preprocess_qc": "latest", "02_labels_splits": "latest"}
AUDIT_DIR = Path(OUT_DRIVE_ROOT) / "05_audit"          # shared by both labellers; never per run
SAMPLE_CSV = AUDIT_DIR / "audit_sample.csv"
OUT_CSV = AUDIT_DIR / f"labels_{LABELLER}_round{ROUND}.csv"
TILE_PX = 96             # crop size, as in the CNN
DISPLAY_SCALE = 3        # tiles drawn at 288 x 288 px
SHOW_OUTLINE = True      # mask outline in yellow on the BF tile
SHOW_CONTEXT = True      # fifth tile: 192 px unmasked BF around the cell
ENABLE_STAGE = False     # optional A11 stage field: NOT planned for now, keep False
OVERWRITE_SAMPLE = False # build mode refuses to overwrite an existing sample unless True
''',
      [(M, "## 3. L3a — build the audit sample (MODE = \"build\", once)\nStrata (mutually exclusive, in this order): discordant (≤ 150, even across FOVs), uncertain (50), fish_pos (25), rest (75 + any discordant shortfall, stratified by FOV). Dev FOVs only, out-of-fold labels from repeat 0. 60 cells are shared; the rest is split 120/120. Contrast is fixed per channel from all dev cells."),
       (C, '''# --- 3.1 Sample + tiles ---
from src import audit, labels, label_tool
import json
if MODE == "build":
    assert OVERWRITE_SAMPLE or not SAMPLE_CSV.exists(), f"{SAMPLE_CSV} exists; the sample is built once (set OVERWRITE_SAMPLE only if you mean it)"
    INP = outputs.resolve_inputs(INPUT_RUNS)
    cells = pd.read_parquet(INP["02_labels_splits"] / "cells_qc.parquet")
    SPLITS = json.loads((INP["02_labels_splits"] / "splits.json").read_text())
    LAB = pd.read_parquet(INP["02_labels_splits"] / "cells.parquet")
    oof = labels.out_of_fold(LAB, 0)
    oof = oof[~oof.fov_id.isin(SPLITS["lockbox"])]
    SAMPLE, POP = audit.make_audit_sample(oof, CFG["audit"])
    kept = cells[cells.kept].set_index("cell_uid")
    # fixed contrast from all dev cells (pixel subsample per FOV)
    rng = np.random.default_rng(0); pix = {"bf": [], "dapi": [], "fish": []}
    tiles, uids = [], []
    for fov in sorted(SPLITS["dev"]):
        arr = dict(np.load(INP["01_preprocess_qc"] / f"preprocessed/{fov}.npz"))
        inm = np.isin(arr["labels"], kept[kept.fov_id == fov].cell_id.values)
        for k in pix:
            v = arr[k][inm]; pix[k].append(rng.choice(v, min(len(v), 20000), replace=False))
        for u in SAMPLE[SAMPLE.fov_id == fov].cell_uid:
            tiles.append(label_tool.cell_tiles(arr, kept.loc[u].rename(u), CFG, TILE_PX)); uids.append(u)
    LIM = label_tool.contrast_limits(pix)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE.to_csv(SAMPLE_CSV, index=False); outputs.save_table(SAMPLE, "audit_sample.csv"); outputs.save_table(POP, "audit_strata.csv")
    label_tool.save_tiles(AUDIT_DIR / "audit_tiles.npz", uids, tiles, LIM)
    print(POP.to_string(index=False)); print(SAMPLE.assigned_to.value_counts().to_string()); print("contrast:", LIM)
    assert len(SAMPLE) == len(uids)
else:
    print('MODE = "label": skipping the build section')'''),
       (M, "## 4. L3b — label (MODE = \"label\")\nOne cell at a time. Click a class or type 1–6 in the key box. Every click is saved to Drive immediately; if Colab disconnects, rerun the notebook and it resumes at the first unlabelled cell. **Back** shows the previous cell; a new click replaces its label. Labellers never discuss cells before the consensus step."),
       (M, "## ✋ MANUAL STEP — label your cells\nRound 1: label all 180 of your cells (60 shared + 120 own). Round 2 (≥ 1 day later): set `ROUND = 2` and relabel your 30 repeat cells. Then run *Save outputs* and the push cells."),
       (C, '''# --- 4.1 Labelling tool ---
if MODE == "label":
    if ROUND == 2:
        label_tool.check_round2_allowed(AUDIT_DIR / f"labels_{LABELLER}_round1.csv", FORCE_ROUND2)
    SAMPLE = pd.read_csv(SAMPLE_CSV)
    TILES, LIM = label_tool.load_tiles(AUDIT_DIR / "audit_tiles.npz")
    TOOL = label_tool.LabelTool(SAMPLE, TILES, LIM, LABELLER, ROUND, OUT_CSV, DISPLAY_SCALE, SHOW_OUTLINE, SHOW_CONTEXT, ENABLE_STAGE)
    print(f"labeller {LABELLER}, round {ROUND}: {len(TOOL.order)} cells, {len(TOOL.done & set(TOOL.order))} already labelled")
    if IN_COLAB or os.environ.get("MF_SHOW_TOOL"):
        TOOL.show()'''),
       (C, '''# --- 4.2 Copy the label files into this run (so the push includes them) ---
for f in sorted(AUDIT_DIR.glob("labels_*_round*.csv")):
    pd.read_csv(f).to_csv(RUN.path(f.name), index=False)
    print("copied", f.name)'''),
       ])

# ----------------------------------------------------------------------------------------
# 06 audit analysis + X2
# ----------------------------------------------------------------------------------------
build("06_audit_analysis",
      title("06 · Audit analysis, consensus, error bars and X2", "κ before discussion, consensus review, FISH label error with CIs, rescoring every model on audited cells, and the DAPI–FISH discordance analysis.",
            "L3c, L3d, X2 (RQ1, RQ5); A10 table (plan steps 10–11)", "`05_audit/*` (05); `cells.parquet`, `splits.json` (02); `preds_baselines.parquet` (03); `preds_cnn.parquet` (04)",
            "`kappa_*.csv`, `audit_consensus.csv`, FISH error tables, `rescored_vs_human.csv`, `X2_agreement.csv`, example tiles", "CPU", "≈ 5 min + the review session"),
      '''
INPUT_RUNS = {"02_labels_splits": "latest", "03_baselines": "latest", "04_cnn_train": "latest"}
AUDIT_DIR = Path(OUT_DRIVE_ROOT) / "05_audit"
LABELLERS = ("A", "B")
REVIEW_CSV = AUDIT_DIR / "review_decisions.csv"
RUN_ABLATIONS = False    # A10: repeat the X2 table with C2 retrained without discordant training cells
''',
      [(M, "## 3. Agreement before discussion (L3c step 1)"),
       (C, '''# --- 3.1 Load labels and compute kappa ---
from src import audit, labels, evaluate, discordance, label_tool
import json
INP = outputs.resolve_inputs(INPUT_RUNS)
SAMPLE = pd.read_csv(AUDIT_DIR / "audit_sample.csv")
L = {(l, r): pd.read_csv(AUDIT_DIR / f"labels_{l}_round{r}.csv") for l in LABELLERS for r in (1, 2)
     if (AUDIT_DIR / f"labels_{l}_round{r}.csv").exists()}
A, B = LABELLERS
k_inter, conf, _ = audit.inter_rater(L[(A, 1)], L[(B, 1)], SAMPLE, CFG["audit"]["n_boot"])
kap = [{"kappa": "inter-rater (shared, round 1)", **k_inter}]
for l in LABELLERS:
    if (l, 2) in L:
        kap.append({"kappa": f"intra-rater {l}", **audit.intra_rater(L[(l, 1)], L[(l, 2)], CFG["audit"]["n_boot"])})
KAP = pd.DataFrame(kap)
outputs.save_table(KAP, "kappa_before_discussion.csv"); outputs.save_table(conf.reset_index(), "kappa_confusion_6x6.csv")
print(KAP.round(3).to_string(index=False)); print(conf)
if k_inter["kappa"] < 0.6:
    print("kappa < 0.6: class rules unclear. Write clearer rules with example tiles and relabel a fresh set of 60 shared cells.")
elif k_inter["kappa"] < 0.8:
    print("kappa 0.6-0.8: acceptable; report as a caveat.")'''),
       (M, "## ✋ MANUAL STEP — consensus review (together)\nBoth labellers sit together and go through every shared cell where they disagree. The tool shows both labels; choose the consensus class and type a one-line reason. Decisions are saved to `05_audit/review_decisions.csv`."),
       (C, '''# --- 3.2 Review tool ---
CONS0 = audit.build_consensus(SAMPLE, L[(A, 1)], L[(B, 1)], pd.read_csv(REVIEW_CSV) if REVIEW_CSV.exists() else None, LABELLERS)
todo = CONS0[CONS0.source == "pending_review"]
print(len(todo), "disagreements still to review")
if len(todo) and (IN_COLAB or os.environ.get("MF_SHOW_TOOL")):
    TILES, LIM = label_tool.load_tiles(AUDIT_DIR / "audit_tiles.npz")
    label_tool.ReviewTool(todo, TILES, LIM, REVIEW_CSV, LABELLERS).show()'''),
       (M, "## 4. Consensus and error bars (L3c, L3d)"),
       (C, '''# --- 4.1 Consensus file ---
CONS = audit.build_consensus(SAMPLE, L[(A, 1)], L[(B, 1)], pd.read_csv(REVIEW_CSV) if REVIEW_CSV.exists() else None, LABELLERS)
assert not (CONS.source == "pending_review").any(), "finish the review step first"
CONS.to_csv(AUDIT_DIR / "audit_consensus.csv", index=False); outputs.save_table(CONS, "audit_consensus.csv")
print(CONS.consensus_label.value_counts().to_string())'''),
       (C, '''# --- 4.2 FISH label error with CIs ---
LAB = pd.read_parquet(INP["02_labels_splits"] / "cells.parquet")
OOF = labels.out_of_fold(LAB, 0)
ERR = audit.fish_error_tables(CONS, OOF, CFG["audit"]["ci_halfwidth_max"])
for k, v in ERR.items():
    outputs.save_table(v, f"fish_label_error_{k}.csv"); print(k); print(v.round(3).to_string(index=False))
if ERR["main"].add_50_cells_each.any():
    print("AUDIT SIZE RULE: a Wilson CI is wider than ±10 points -> both labellers add 50 more cells each from the rest stratum.")'''),
       (C, '''# --- 4.3 Rescore every model on audited test cells (vs consensus) ---
P = pd.concat([pd.read_parquet(INP["03_baselines"] / "preds_baselines.parquet"),
               pd.read_parquet(INP["04_cnn_train"] / "preds_cnn.parquet")], ignore_index=True)
RES = pd.DataFrame([evaluate.rescore_vs_human(g[g.role == "test"], CONS, m) for m, g in P.groupby("model")])
outputs.save_table(RES, "rescored_vs_human.csv"); print(RES.round(3).to_string(index=False))'''),
       (M, "## 5. X2 — DAPI–FISH disagreements\nFor discordant cells with a consensus of infected / uninfected: the share where each method agrees with the human label (Wilson CI), separately for D+F− and D−F+. **Caveat:** the BF models were trained on FISH labels, so siding with the human against FISH is conservative evidence."),
       (C, '''# --- 5.1 Agreement table ---
mp = {m: P[P.model == m] for m in ("B2", "B6", "C2", "C4") if m in set(P.model)}
X2, OTHER, X2CELLS = discordance.discordant_table(OOF, CONS, mp)
outputs.save_table(X2, "X2_agreement.csv"); outputs.save_table(OTHER, "X2_other_classes.csv")
print(X2.round(3).to_string(index=False))
PER = discordance.per_labeller_tables(OOF, CONS, mp, LABELLERS)
for l, t in PER.items():
    outputs.save_table(t, f"X2_agreement_labeller_{l}.csv")
flip = discordance.conclusion_flips(PER[A], PER[B])
print("conclusion flips between labellers -> RQ5 inconclusive" if flip else "conclusion is the same for both labellers")
TILES, LIM = label_tool.load_tiles(AUDIT_DIR / "audit_tiles.npz")
fig = discordance.example_tiles_figure(X2CELLS, TILES, LIM); outputs.save_fig(fig, "X2_examples.png", dpi=120); plt.close(fig)'''),
       (C, '''# --- 5.2 A10: X2 with C2 retrained without discordant training cells ---
if RUN_ABLATIONS and "A10" in set(P.model):
    t10, _, _ = discordance.discordant_table(OOF, CONS, {**mp, "C2": P[P.model == "A10"]})
    outputs.save_table(t10, "X2_agreement_A10.csv"); print(t10.round(3).to_string(index=False))
else:
    print("A10 skipped (RUN_ABLATIONS False or no A10 predictions)")'''),
       ])

# ----------------------------------------------------------------------------------------
# 07 Grad-CAM + spatial
# ----------------------------------------------------------------------------------------
build("07_gradcam_spatial",
      title("07 · Grad-CAM localisation (X1) and DNA–rRNA spatial analysis (X3)", "Where do C2 (BF) and C3 (DAPI, positive control) look, measured against the FISH-marked parasite; Pearson / Manders / DAPI spot counts in FISH-positive cells.",
            "X1 (RQ6), X3 (RQ7); A9 (plan step 12)", "checkpoints + crops (04); `cells.parquet`, `label_fits.csv`, `splits.json` (02); `preprocessed/*.npz` (01)",
            "`gradcam_<model>_fold<k>.npz`, `X1_per_cell.csv`, `X1_summary.csv`, figure; `spatial.parquet`, `X3_summary.csv`, violin plots", "GPU for X1", "≈ 15 min"),
      '''
INPUT_RUNS = {"01_preprocess_qc": "latest", "02_labels_splits": "latest", "04_cnn_train": "latest"}
MODELS_X1 = ["C2", "C3"]   # C2 = the real test (BF); C3 = positive control (DAPI). Not C5.
RUN_ABLATIONS = False      # A9: Integrated Gradients (captum) instead of Grad-CAM, for C2
N_EXAMPLES = 12            # cells in the example figure (failures included)
''',
      [(M, "## 3. GPU and inputs"),
       (C, GPU_CHECK),
       (C, '''# --- 3.2 Load inputs ---
if RUN_ABLATIONS and IN_COLAB:
    !pip install -q captum
from src import crops, cnn, gradcam, spatial, labels
import json, torch
INP = outputs.resolve_inputs(INPUT_RUNS)
LAB = pd.read_parquet(INP["02_labels_splits"] / "cells.parquet")
FITS = pd.read_csv(INP["02_labels_splits"] / "label_fits.csv")
SPLITS = json.loads((INP["02_labels_splits"] / "splits.json").read_text())
cells = pd.read_parquet(INP["02_labels_splits"] / "cells_qc.parquet")
STORE = crops.CropStore(sorted((INP["04_cnn_train"] / "crops").glob("*.npz")))
FISH_CUT = labels.cutoffs_by_fold(FITS, "fish")                 # in normalised score units
NORM = cells.set_index("cell_uid").fish_norm_factor              # raw counts = normalised / factor
print(len(STORE.uids), "crops")'''),
       (M, "## 4. X1 — Grad-CAM\nPer fold of repeat 0, seed 0 checkpoints. Cells: test cells with `label_fish = positive`, split into true positives and false negatives at the fold's t; for C2 also D+F− cells. Parasite region = cell pixels with FISH above the fold's FISH cutoff."),
       (C, '''# --- 4.1 Maps and localisation scores ---
rows = []
for model in MODELS_X1 + (["C2_IG"] if RUN_ABLATIONS else []):
    exp = "C2" if model == "C2_IG" else model
    for fold in CFG["cnn"]["folds"]:
        rd = cnn.run_dir_for(INP["04_cnn_train"], exp, 0, fold, 0)
        if not (rd / "done.json").exists():
            print("missing", rd.name, "for", exp); continue
        info = json.loads((rd / "done.json").read_text())
        lab = LAB[(LAB.repeat == 0) & (LAB.fold == fold) & (LAB.role == "test") & ~LAB.excluded]
        preds = pd.read_parquet(rd / "preds.parquet").set_index("cell_uid")
        pos = lab[lab.label_fish == "positive"].copy()
        pos["subset"] = np.where(preds.loc[pos.cell_uid, "p"].values >= info["t"], "TP", "FN")
        sel = [pos]
        if exp == "C2":
            dfn = lab[(lab.call_dapi == "positive") & (lab.label_fish == "negative")].assign(subset="D+F-")
            sel.append(dfn)
        sel = pd.concat(sel)
        if sel.empty: continue
        chans = cnn.EXPERIMENTS[exp]["channels"]
        x = STORE.stack(sel.cell_uid, chans)
        m, s = np.array(info["norm"]["mean"], np.float32), np.array(info["norm"]["std"], np.float32)
        xn = (x - m[None, :, None, None]) / s[None, :, None, None]
        net = cnn.load_model(exp, CFG, rd / "best.pt", DEVICE)
        maps = gradcam.ig_maps(net, xn) if model == "C2_IG" else gradcam.gradcam_maps(net, xn)
        meas = STORE.stack(sel.cell_uid, ["meas"])[:, 0] > 0.5
        fish = STORE.stack(sel.cell_uid, ["fish"])[:, 0]
        cut = FISH_CUT[(0, fold)] / NORM.loc[sel.cell_uid].values     # cutoff in raw counts per cell's FOV
        tab, mm = gradcam.localisation(maps, meas, fish, cut, CFG["gradcam"]["tolerance_px"], CFG["gradcam"]["n_random"], fold)
        tab = pd.concat([sel[["cell_uid", "fov_id", "subset"]].reset_index(drop=True), tab], axis=1).assign(model=model, fold=fold, p=preds.loc[sel.cell_uid, "p"].values)
        outputs.save_array(f"gradcam_{model}_fold{fold}", maps=mm, cell_uid=np.asarray(sel.cell_uid.tolist(), dtype=str))
        rows.append(tab)
X1 = pd.concat(rows, ignore_index=True)
outputs.save_table(X1, "X1_per_cell.csv")
SUM = gradcam.summary_table(X1, CFG["eval"]["n_boot"])
outputs.save_table(SUM, "X1_summary.csv"); print(SUM.round(3).to_string(index=False))'''),
       (C, '''# --- 4.2 Example figure (C2; includes misses) ---
ex = X1[(X1.model == "C2") & X1.hit.notna()]
ex = pd.concat([ex[ex.hit == 1].head(N_EXAMPLES // 2), ex[ex.hit == 0].head(N_EXAMPLES - N_EXAMPLES // 2)])
if len(ex):
    maps = np.concatenate([np.load(RUN.path(f"gradcam_C2_fold{f}.npz"))["maps"][[list(np.load(RUN.path(f"gradcam_C2_fold{f}.npz"))["cell_uid"]).index(u)]]
                           for u, f in zip(ex.cell_uid, ex.fold)]).astype(np.float32)
    bf = STORE.stack(ex.cell_uid, ["bf"])[:, 0]
    reg = (STORE.stack(ex.cell_uid, ["fish"])[:, 0] > (np.array([FISH_CUT[(0, f)] for f in ex.fold]) / NORM.loc[ex.cell_uid].values)[:, None, None]) & (STORE.stack(ex.cell_uid, ["meas"])[:, 0] > 0.5)
    fig = gradcam.example_figure(bf, maps, reg, [f"{s} hit={int(h)} p={p:.2f}" for s, h, p in zip(ex.subset, ex.hit, ex.p)])
    outputs.save_fig(fig, "X1_examples.png", dpi=120); plt.close(fig)'''),
       (M, "## 5. X3 — DNA–rRNA spatial organisation\nFISH-positive, QC-passing cells of the 18 dev FOVs (GMMs fitted on all dev FOVs). Pearson r, Manders M1 (DAPI in FISH-positive pixels) and M2 (FISH in DAPI-positive pixels), DAPI spot count. Stage is not inferred."),
       (C, '''# --- 5.1 Per-cell measurements ---
fs = FITS[(FITS.repeat == -1)].set_index("score").cutoff
pos = LAB[(LAB.repeat == -1) & (LAB.role == "dev_all") & (LAB.label_fish == "positive") & ~LAB.excluded]
pos = pos.merge(cells[["cell_uid", "cell_id"]], on="cell_uid")
tabs = []
for fov, g in pos.groupby("fov_id"):
    arr = dict(np.load(INP["01_preprocess_qc"] / f"preprocessed/{fov}.npz"))
    fac = float(cells.loc[cells.fov_id == fov, "fish_norm_factor"].iloc[0])
    tabs.append(spatial.fov_spatial(arr, g, CFG, fs["dapi"], fs["fish"] / fac))   # FISH cutoff back to raw counts
X3 = pd.concat(tabs, ignore_index=True)
outputs.save_table(X3, "spatial.parquet")
S3 = spatial.summary(X3); outputs.save_table(S3, "X3_summary.csv")
print(S3.head(1).round(3).T.to_string())
fig = spatial.violin_figure(X3); outputs.save_fig(fig, "X3_violins.png"); plt.close(fig)'''),
       ])

# ----------------------------------------------------------------------------------------
# 08 evaluate + report
# ----------------------------------------------------------------------------------------
build("08_evaluate_report",
      title("08 · Evaluation and report tables", "Main results table (pooled PR-AUC etc. with FOV cluster-bootstrap CIs and fold mean ± std), paired differences, curves, parasitemia plots, calibration, flag splits, ablations. Run once after training (first pass) and again at the end (final pass).",
            "metrics for B0–B6, C1–C5, ablations (plan steps 6 and 13)", "`qc_report.csv`, `cells_qc.parquet` (01/02); preds (03, 04); final pass also 06 and 07 tables",
            "`main_results.csv`, `paired_differences.csv`, figures, `flag_splits.csv`, `ablations.csv`, `report.md`", "CPU", "≈ 10–20 min (bootstrap)"),
      '''
PASS = "first"           # "first" (plan step 6) or "final" (plan step 13: adds the 06 and 07 tables)
INPUT_RUNS = {"01_preprocess_qc": "latest", "02_labels_splits": "latest", "03_baselines": "latest", "04_cnn_train": "latest"}
FINAL_INPUTS = {"06_audit_analysis": "latest", "07_gradcam_spatial": "latest"}
MODEL_ORDER = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "C1", "C2", "C3", "C4", "C5"]
MATCHED_PAIRS = [("C2", "B2"), ("C3", "B4"), ("C4", "B6"), ("B6", "B4"), ("C4", "C3")]
PARASITEMIA_MODELS = ["B2", "B6", "C2", "C4"]
''',
      [(M, "## 3. Load predictions"),
       (C, '''# --- 3.1 All predictions ---
from src import evaluate
INP = outputs.resolve_inputs(INPUT_RUNS | (FINAL_INPUTS if PASS == "final" else {}))
P = pd.concat([pd.read_parquet(INP["03_baselines"] / "preds_baselines.parquet"),
               pd.read_parquet(INP["04_cnn_train"] / "preds_cnn.parquet")], ignore_index=True)
cells = pd.read_parquet(INP["02_labels_splits"] / "cells_qc.parquet")
D = {m: evaluate.scored(g) for m, g in P.groupby("model")}
print(sorted(D))'''),
       (M, "## 4. Main results table\nPooled out-of-fold (per repeat, then averaged) with a 95% FOV cluster-bootstrap CI; fold mean ± std; confusion counts; parasitemia error per FOV. PR-AUC is primary. Main metrics exclude uncertain FISH labels and `wbc_suspect` cells."),
       (C, '''# --- 4.1 One row per experiment ---
nb = CFG["eval"]["n_boot"]
RES = pd.DataFrame([evaluate.results_row(D[m], m, nb) for m in MODEL_ORDER if m in D])
outputs.save_table(RES, "main_results.csv")
show = ["model", "n_cells", "n_pos", "pr_auc", "pr_auc_lo", "pr_auc_hi", "pr_auc_fold_mean", "pr_auc_fold_std", "roc_auc", "sensitivity", "specificity", "f1", "parasitemia_mae"]
print(RES[show].round(3).to_string(index=False))'''),
       (C, '''# --- 4.2 C2 per seed (seed spread) ---
seeds = [m for m in D if m.startswith("C2_seed")]
if seeds:
    SEED = pd.DataFrame([evaluate.results_row(D[m], m, nb) for m in seeds])
    outputs.save_table(SEED, "C2_per_seed.csv")
    print(SEED[["model", "pr_auc", "roc_auc", "sensitivity", "specificity"]].round(3).to_string(index=False))
    print("C2 PR-AUC spread across seeds: sd =", round(SEED.pr_auc.std(), 4))'''),
       (C, '''# --- 4.3 Paired differences ---
PD = pd.DataFrame([{"pair": f"{a} - {b}", **evaluate.paired_difference(D[a], D[b], "pr_auc", nb)}
                   for a, b in MATCHED_PAIRS if a in D and b in D])
outputs.save_table(PD, "paired_differences.csv"); print(PD.round(4).to_string(index=False))'''),
       (M, "## 5. Figures"),
       (C, '''# --- 5.1 ROC/PR curves, parasitemia, calibration ---
for m, d in D.items():
    if m.startswith("C2_seed"): continue
    fig = evaluate.plot_curves(d, m); outputs.save_fig(fig, f"curves/{m}.png", dpi=110); plt.close(fig)
    fig = evaluate.plot_calibration(evaluate.calibration_table(d, CFG["eval"]["calib_bins"]), m)
    outputs.save_fig(fig, f"calibration/{m}.png", dpi=110); plt.close(fig)
PAR = []
for m in PARASITEMIA_MODELS:
    if m in D:
        par = evaluate.parasitemia_table(D[m]); PAR.append(par.assign(model=m))
        fig = evaluate.plot_parasitemia(par, m); outputs.save_fig(fig, f"parasitemia/{m}.png", dpi=110); plt.close(fig)
if PAR: outputs.save_table(pd.concat(PAR), "parasitemia_per_fov.csv")'''),
       (C, '''# --- 5.2 CNN training summary ---
runs = pd.read_csv(INP["04_cnn_train"] / "cnn_runs.csv")
cnt = runs.groupby("exp").agg(best_epoch_mean=("best_epoch", "mean"), best_epoch_sd=("best_epoch", "std"), n_runs=("exp", "size"),
                              near_ceiling=("near_ceiling", "sum"), minutes_per_run=("seconds_total", lambda s: s.mean() / 60)).reset_index()
outputs.save_table(cnt, "cnn_training_summary.csv"); print(cnt.round(2).to_string(index=False))'''),
       (M, "## 6. Flags, flagged FOVs and ablations"),
       (C, '''# --- 6.1 Metrics split by blurry / crenated / clumped (C2 and B2) ---
FL = pd.concat([evaluate.flag_split_table(D[m], cells, m) for m in ("C2", "B2") if m in D], ignore_index=True)
outputs.save_table(FL, "flag_splits.csv"); print(FL.round(3).to_string(index=False))'''),
       (C, '''# --- 6.2 With and without FOVs with > 10 % wrong masks (qc_report.mask_error_pct) ---
qc = pd.read_csv(INP["01_preprocess_qc"] / "qc_report.csv")
bad = qc.loc[qc.mask_error_pct > CFG["qc"]["mask_error_flag_pct"], "fov_id"].tolist()
if qc.mask_error_pct.isna().all(): print("mask_error_pct not filled in yet (manual step in 01)")
if bad:
    W = pd.DataFrame([evaluate.results_row(D[m][~D[m].fov_id.isin(bad)], m, nb) for m in MODEL_ORDER if m in D])
    outputs.save_table(W, "main_results_without_flagged_fovs.csv"); print("without", bad); print(W[show].round(3).to_string(index=False))
else:
    print("no FOV above the mask-error limit")'''),
       (C, '''# --- 6.3 Ablations vs C2 seed 0 (and B2 for A6) ---
abl = [m for m in D if m.startswith("A") or "_A6_" in m]
if abl:
    ref = {"C": "C2_seed0" if "C2_seed0" in D else "C2", "B": "B2"}
    rows = []
    for m in abl:
        r = ref["B"] if m.startswith("B2") else ref["C"]
        rows.append({**evaluate.results_row(D[m], m, nb), "reference": r,
                     **{f"diff_{k}": v for k, v in evaluate.paired_difference(D[m], D[r], "pr_auc", nb).items() if k in ("diff", "lo", "hi")}})
    AB = pd.DataFrame(rows); outputs.save_table(AB, "ablations.csv")
    print(AB[["model", "reference", "pr_auc", "diff_diff", "diff_lo", "diff_hi"]].round(3).to_string(index=False))
else:
    print("no ablation predictions found")'''),
       (M, "## 7. Final pass: collect the audit, X1, X2, X3 tables"),
       (C, '''# --- 7.1 Report index ---
lines = [f"# Results ({PASS} pass), run {RUN.run_id}", "", "Inputs: " + ", ".join(f"{k}={v.name}" for k, v in INP.items()), ""]
if PASS == "final":
    for step, names in {"06_audit_analysis": ["kappa_before_discussion.csv", "fish_label_error_main.csv", "rescored_vs_human.csv", "X2_agreement.csv"],
                        "07_gradcam_spatial": ["X1_summary.csv", "X3_summary.csv"]}.items():
        for n in names:
            f = INP[step] / n
            if f.exists():
                t = pd.read_csv(f); outputs.save_table(t, f"final/{n}")
                lines += [f"## {n}", "", "```", t.round(3).to_string(index=False), "```", ""]
lines += ["## main_results.csv", "", "```", RES[show].round(3).to_string(index=False), "```"]
RUN.path("report.md").write_text("\\n".join(lines)); print("\\n".join(lines[:40]))'''),
       ])

# ----------------------------------------------------------------------------------------
# 09 lockbox
# ----------------------------------------------------------------------------------------
build("09_lockbox",
      title("09 · Lockbox (run once, last)", "Freeze every choice, train the final models on the dev FOVs and evaluate them once on the 3 lockbox FOVs.",
            "final check (plan step 15)", "`splits.json`, `cells.parquet` (02); features (03); crops (04)",
            "`preds_lockbox.parquet`, `lockbox_results.csv`, `lockbox_parasitemia.csv`", "GPU", "≈ 30–60 min"),
      '''
CONFIRM_FROZEN = False   # set True only when every choice is frozen. Lockbox numbers are looked at ONCE.
INPUT_RUNS = {"02_labels_splits": "latest", "03_baselines": "latest", "04_cnn_train": "latest"}
MODELS_B = ["B0", "B1", "B2", "B3", "B4", "B5", "B6"]
MODELS_C = ["C2", "C1", "C3", "C4", "C5"]
''',
      [(M, "## 3. Freeze check, GPU and inputs"),
       (C, '''# --- 3.1 Freeze check ---
assert CONFIRM_FROZEN, "Set CONFIRM_FROZEN = True only when every choice is final (plan step 15)."'''),
       (C, GPU_CHECK),
       (C, '''# --- 3.3 Load inputs ---
from src import classic, cnn, crops, evaluate, labels
import json
INP = outputs.resolve_inputs(INPUT_RUNS)
SPLITS = json.loads((INP["02_labels_splits"] / "splits.json").read_text())
LAB = pd.read_parquet(INP["02_labels_splits"] / "cells.parquet")
cells = pd.read_parquet(INP["02_labels_splits"] / "cells_qc.parquet")
BASE = pd.read_parquet(INP["03_baselines"] / "features.parquet"); FF = pd.read_parquet(INP["03_baselines"] / "features_fold.parquet")
STORE = crops.CropStore(sorted((INP["04_cnn_train"] / "crops").glob("*.npz")))
FLAB = labels.labels_for_final(LAB, SPLITS)
print("lockbox FOVs:", SPLITS["lockbox"], "| final fit:", len(SPLITS["final"]["fit"]), "FOVs | final val:", SPLITS["final"]["val"])'''),
       (M, "## 4. Final models\nLabels: GMMs fitted on all 18 dev FOVs. Models: fit on 16 dev FOVs, early stopping and t on the 2 final validation FOVs. C2: 3 seeds, averaged."),
       (C, '''# --- 4.1 Baselines ---
PB, _ = classic.run_final(MODELS_B, LAB, BASE, FF, SPLITS, CFG)'''),
       (C, '''# --- 4.2 CNNs ---
out = []
fit, val = SPLITS["final"]["fit"], SPLITS["final"]["val"]
for e in MODELS_C:
    ps = [cnn.train_run(e, STORE, FLAB, cells, -1, -1, fit, val, SPLITS["lockbox"], s, CFG,
                        cnn.run_dir_for(RUN.drive_dir, e, -1, -1, s), test_role="lockbox", device=DEVICE) for s in cnn.seeds_for(e, CFG)]
    q = pd.concat(ps, ignore_index=True)
    out.append(cnn.combine_seeds(q, e, CFG["eval"]["target_sensitivity"]) if q.seed.nunique() > 1 else q)
PL = pd.concat([PB] + out, ignore_index=True)
outputs.save_table(PL, "preds_lockbox.parquet")'''),
       (M, "## 5. Lockbox metrics (looked at once)"),
       (C, '''# --- 5.1 Metrics on the 3 lockbox FOVs ---
rows, pars = [], []
for m, g in PL.groupby("model"):
    d = evaluate.scored(g, role="lockbox")
    pm = evaluate.point_metrics(d.y, d.p, d.yhat)
    s, sp = utils.wilson_ci(pm["tp"], pm["tp"] + pm["fn"]), utils.wilson_ci(pm["tn"], pm["tn"] + pm["fp"])
    rows.append({"model": m, **pm, "sens_lo": s[1], "sens_hi": s[2], "spec_lo": sp[1], "spec_hi": sp[2]})
    pars.append(evaluate.parasitemia_table(d).assign(model=m))
LR = pd.DataFrame(rows); outputs.save_table(LR, "lockbox_results.csv"); outputs.save_table(pd.concat(pars), "lockbox_parasitemia.csv")
print(LR[["model", "n", "n_pos", "pr_auc", "roc_auc", "sensitivity", "specificity"]].round(3).to_string(index=False))'''),
       ], resume='"latest"')

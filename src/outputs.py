"""Output helpers: one run folder per notebook execution, on Drive and mirrored in the repo.

Layout (same relative path in both places):
    Drive: <out_drive_root>/<step>/<RUN_ID>/...
    Repo:  <repo_root>/outputs/<step>/<RUN_ID>/...
Everything is written to Drive. `finish_run` copies small readable files
(.csv .json .yaml .md .png .pdf, < 5 MB) into the repo and lists every other file in
drive_manifest.csv (relative path, size, MD5).
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import ensure_dir, to_jsonable

REPO_EXTS = {".csv", ".json", ".yaml", ".md", ".png", ".pdf"}
REPO_MAX_BYTES = 5 * 1024 * 1024
PACKAGES = ["numpy", "pandas", "scipy", "scikit-image", "scikit-learn", "tifffile", "torch",
            "torchvision", "grad-cam", "statsmodels", "pyarrow", "captum"]


@dataclass
class Run:
    step: str
    run_id: str
    out_drive_root: Path
    repo_root: Path
    seed: int | None = None
    config_path: str = "config.yaml"
    start_time: str = ""
    inputs: dict = field(default_factory=dict)

    @property
    def drive_dir(self) -> Path:
        return self.out_drive_root / self.step / self.run_id

    @property
    def repo_dir(self) -> Path:
        return self.repo_root / "outputs" / self.step / self.run_id

    def path(self, name: str) -> Path:
        """Drive path for an output file `name` (may contain sub-folders); parent is created."""
        p = self.drive_dir / name
        ensure_dir(p.parent)
        return p


_RUN: Run | None = None


def _git_hash(repo_root: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "nogit"


def start_run(step: str, out_drive_root: str | Path, repo_root: str | Path | None = None,
              seed: int | None = None, resume: str | None = None, config_path: str = "config.yaml") -> Run:
    """Create (or resume) a run folder for notebook `step`.

    resume: None = new run; "latest" = the most recently *started* run of this step
    (used by GPU notebooks to continue after a Colab disconnect); or an explicit RUN_ID.
    Returns the Run, which is also stored as the module's current run.
    """
    global _RUN
    out_drive_root = Path(out_drive_root)
    repo_root = Path(repo_root) if repo_root else Path.cwd()
    step_dir = ensure_dir(out_drive_root / step)
    run_id = None
    if resume:
        if resume == "latest":
            f = step_dir / "latest_started.txt"
            run_id = f.read_text().strip() if f.exists() else None
            if run_id is None:
                print(f"No earlier run of {step} to resume; starting a new one.")
        else:
            run_id = resume
    if run_id is None:
        run_id = f"{_dt.datetime.now().strftime('%Y%m%d_%H%M')}_{_git_hash(repo_root)}"
    _RUN = Run(step=step, run_id=run_id, out_drive_root=out_drive_root, repo_root=repo_root,
               seed=seed, config_path=config_path,
               start_time=_dt.datetime.now(_dt.timezone.utc).isoformat())
    ensure_dir(_RUN.drive_dir)
    (step_dir / "latest_started.txt").write_text(run_id)
    print(f"RUN_ID = {run_id}\n  Drive: {_RUN.drive_dir}\n  Repo:  {_RUN.repo_dir}")
    return _RUN


def current_run() -> Run:
    if _RUN is None:
        raise RuntimeError("Call outputs.start_run(...) first (setup cell).")
    return _RUN


def resolve_input(step: str, run_id: str = "latest", out_drive_root: str | Path | None = None) -> Path:
    """Return the Drive folder of an earlier step's run. "latest" reads <step>/latest.txt."""
    root = Path(out_drive_root) if out_drive_root else current_run().out_drive_root
    if run_id == "latest":
        f = root / step / "latest.txt"
        if not f.exists():
            raise FileNotFoundError(f"No finished run of {step} under {root} (missing {f}). Run that notebook first.")
        run_id = f.read_text().strip()
    p = root / step / run_id
    if not p.exists():
        raise FileNotFoundError(f"Input run folder does not exist: {p}")
    return p


def resolve_inputs(input_runs: dict[str, str]) -> dict[str, Path]:
    """Resolve every entry of a notebook's INPUT_RUNS; print and record the resolved ids."""
    out = {}
    for step, rid in input_runs.items():
        p = resolve_input(step, rid)
        out[step] = p
        print(f"input {step}: {p.name}")
    if _RUN is not None:
        _RUN.inputs.update({k: v.name for k, v in out.items()})
    return out


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    """Save a DataFrame as .csv or .parquet (by extension of `name`). Returns the Drive path."""
    p = current_run().path(name)
    if p.suffix == ".parquet":
        df.to_parquet(p, index=index)
    else:
        df.to_csv(p, index=index)
    return p


def save_fig(fig, name: str, dpi: int = 200) -> Path:
    p = current_run().path(name if Path(name).suffix else name + ".png")
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    return p


def save_json(obj: Any, name: str) -> Path:
    p = current_run().path(name if name.endswith(".json") else name + ".json")
    p.write_text(json.dumps(to_jsonable(obj), indent=2))
    return p


def save_array(name: str, **arrays) -> Path:
    """Save arrays into one compressed .npz on Drive."""
    import numpy as np

    p = current_run().path(name if name.endswith(".npz") else name + ".npz")
    np.savez_compressed(p, **arrays)
    return p


def save_checkpoint(state: dict, name: str) -> Path:
    """torch.save to Drive, written atomically (tmp file then rename) so a disconnect cannot corrupt it."""
    import torch

    p = current_run().path(name if name.endswith(".pt") else name + ".pt")
    tmp = p.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(p)
    return p


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> dict:
    from importlib import metadata

    v = {"python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            v[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return v


def _gpu_name() -> str | None:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        return None


def finish_run(extra: dict | None = None) -> Path:
    """Write run_info.json, mirror small files to the repo, list large ones, update latest.txt."""
    run = current_run()
    cfg_hash = _md5(Path(run.config_path)) if Path(run.config_path).exists() else None
    info = {
        "run_id": run.run_id, "step": run.step, "git_commit": _git_hash(run.repo_root),
        "config_md5": cfg_hash, "seed": run.seed, "inputs": run.inputs,
        "versions": _versions(), "gpu": _gpu_name(), "start_time_utc": run.start_time,
        "end_time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }
    if extra:
        info.update(extra)
    save_json(info, "run_info.json")

    rows, n_copied = [], 0
    for f in sorted(run.drive_dir.rglob("*")):
        if not f.is_file() or f.name == "drive_manifest.csv":
            continue
        rel = f.relative_to(run.drive_dir)
        size = f.stat().st_size
        if f.suffix.lower() in REPO_EXTS and size < REPO_MAX_BYTES:
            dst = run.repo_dir / rel
            ensure_dir(dst.parent)
            shutil.copy2(f, dst)
            n_copied += 1
        else:
            rows.append({"path": rel.as_posix(), "bytes": size, "md5": _md5(f)})
    man = pd.DataFrame(rows, columns=["path", "bytes", "md5"])
    man.to_csv(run.drive_dir / "drive_manifest.csv", index=False)
    ensure_dir(run.repo_dir)
    man.to_csv(run.repo_dir / "drive_manifest.csv", index=False)
    (run.out_drive_root / run.step / "latest.txt").write_text(run.run_id)
    print(f"finished {run.step}/{run.run_id}: {n_copied} files mirrored to repo, {len(rows)} Drive-only files listed")
    return run.drive_dir

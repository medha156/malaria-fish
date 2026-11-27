import json

import numpy as np
import pandas as pd

from src import outputs


def test_run_lifecycle(tmp_path):
    drive, repo = tmp_path / "drive", tmp_path / "repo"
    repo.mkdir()
    run = outputs.start_run("01_preprocess_qc", drive, repo_root=repo, seed=0)
    outputs.save_table(pd.DataFrame({"a": [1, 2]}), "small.csv")
    outputs.save_table(pd.DataFrame({"a": range(10)}), "cells.parquet")
    outputs.save_json({"x": np.int64(3)}, "info")
    outputs.save_array("arr/big", x=np.random.rand(100, 100))
    (run.path("huge.csv")).write_bytes(b"0" * (6 * 1024 * 1024))
    outputs.finish_run()
    assert (repo / "outputs/01_preprocess_qc" / run.run_id / "small.csv").exists()
    assert (repo / "outputs/01_preprocess_qc" / run.run_id / "info.json").exists()
    assert (repo / "outputs/01_preprocess_qc" / run.run_id / "run_info.json").exists()
    assert not (repo / "outputs/01_preprocess_qc" / run.run_id / "huge.csv").exists()
    assert not (repo / "outputs/01_preprocess_qc" / run.run_id / "cells.parquet").exists()
    man = pd.read_csv(repo / "outputs/01_preprocess_qc" / run.run_id / "drive_manifest.csv")
    assert set(man.path) == {"cells.parquet", "arr/big.npz", "huge.csv"}
    assert (drive / "01_preprocess_qc/latest.txt").read_text() == run.run_id
    info = json.loads((run.drive_dir / "run_info.json").read_text())
    assert info["run_id"] == run.run_id and "versions" in info
    assert outputs.resolve_input("01_preprocess_qc", "latest", drive) == run.drive_dir


def test_resume_latest(tmp_path):
    r1 = outputs.start_run("04_cnn_train", tmp_path, repo_root=tmp_path)
    r2 = outputs.start_run("04_cnn_train", tmp_path, repo_root=tmp_path, resume="latest")
    assert r1.run_id == r2.run_id

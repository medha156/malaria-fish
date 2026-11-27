import numpy as np
import pytest
import tifffile

from src import io

RESTS = ["Export_transmitted_flatfield", "decon_Export_Dapi Admin", "decon_Export_TRITC KSLY", "cellpose_labels"]
IGNORED = ["Export_transmitted ", "decon_Export", "decon_overlay", "cellpose_masks", "cellpose_outlines", "decon_overlay_BF"]


def _make_fov(root, folder, token, size=32, skip=None, extra=None, seed=0):
    d = root / f"20261111_Pfal_FISH_{folder}"
    d.mkdir()
    rng = np.random.default_rng(seed)
    for r in RESTS + IGNORED:
        if r == skip:
            continue
        tifffile.imwrite(d / f"20261111_Pfal_FISH_{token}_{r}.tif", rng.integers(0, 1000, (size, size), dtype=np.uint16))
    tifffile.imwrite(d / f"._20261111_Pfal_FISH_{token}_cellpose_labels.tif", np.zeros((2, 2), np.uint16))
    if extra:
        tifffile.imwrite(d / extra, np.zeros((size, size), np.uint16))
    return d


def test_both_naming_styles(tmp_path):
    _make_fov(tmp_path, "r1c4", "010", seed=1)
    _make_fov(tmp_path, "r3c5", "r3c5", seed=2)
    fovs = io.list_fovs(tmp_path)
    assert list(fovs) == ["r1c4", "r3c5"]
    for d in fovs.values():
        f = io.find_files(d)
        assert all(f[k] is not None for k in io.KEYS)
        assert f["bf"].name.endswith("_Export_transmitted_flatfield.tif")
        assert not f["labels"].name.startswith("._")
    man = io.check_fovs(tmp_path, expected_n=2, image_size=32)
    assert set(man.columns) >= {"fov_id", "batch_id", "dapi_md5"}
    assert (man.batch_id == 1).all()
    x = io.load_fov(tmp_path, "r1c4")
    assert x["dapi"].dtype == np.float32 and x["labels"].dtype == np.int32


def test_missing_key_fails(tmp_path):
    _make_fov(tmp_path, "r1c1", "001", skip="decon_Export_TRITC KSLY")
    with pytest.raises(ValueError, match="missing"):
        io.check_fovs(tmp_path, image_size=32)


def test_two_files_for_one_key_fails(tmp_path):
    _make_fov(tmp_path, "r1c1", "001", extra="other_cellpose_labels.tif")
    with pytest.raises(ValueError, match="match key"):
        io.find_files(tmp_path / "20261111_Pfal_FISH_r1c1")


def test_wrong_size_and_duplicates_fail(tmp_path):
    _make_fov(tmp_path, "r1c1", "001", size=16)
    with pytest.raises(ValueError, match="shape"):
        io.check_fovs(tmp_path, image_size=32)


def test_duplicate_dapi_fails(tmp_path):
    _make_fov(tmp_path, "r1c1", "001", seed=5)
    _make_fov(tmp_path, "r1c2", "002", seed=5)
    with pytest.raises(ValueError, match="identical"):
        io.check_fovs(tmp_path, image_size=32)


def test_match_key_whitespace():
    assert io.match_key("x_001_cellpose_labels .tif") == "labels"
    assert io.match_key("x_001_Export_transmitted .tif") is None
    assert io.match_key("x_001_decon_Export.tif") is None


def test_exclude_fovs(tmp_path):
    """Extra folders listed in config data.exclude_fovs are not FOVs (user decision: 004, 006)."""
    _make_fov(tmp_path, "r1c4", "010", seed=1)
    _make_fov(tmp_path, "004", "004", seed=3)
    _make_fov(tmp_path, "006", "006", seed=4)
    assert list(io.list_fovs(tmp_path, exclude=["004", "006"])) == ["r1c4"]
    man = io.check_fovs(tmp_path, expected_n=1, image_size=32, exclude=["004", "006"])
    assert man.fov_id.tolist() == ["r1c4"]
    with pytest.raises(ValueError):
        io.check_fovs(tmp_path, expected_n=1, image_size=32)


def test_fish_shift_logged_not_applied(cfg):
    """DAPI<->FISH shift is estimated and logged but FISH is never moved (user decision)."""
    from src import preprocess
    rng = np.random.default_rng(0)
    lab = np.zeros((64, 64), np.int32); lab[10:30, 10:30] = 1; lab[35:55, 35:55] = 2
    dapi = rng.normal(100, 5, lab.shape).astype(np.float32); dapi[18:22, 18:22] += 500
    fish = np.roll(dapi, (6, -4), axis=(0, 1))                       # FISH displaced by 7 px
    arr, rec = preprocess.preprocess_fov({"dapi": dapi, "fish": fish, "bf": np.ones_like(dapi), "labels": lab}, cfg)
    assert rec["shift_fish_applied"] is False
    assert rec["shift_fish_px"] > cfg["preprocess"]["fish_shift_review_px"] and rec["shift_fish_review"]
    np.testing.assert_allclose(arr["fish"], np.clip(fish - rec["bg_fish"], 0, None))

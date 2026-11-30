"""The cached shielding tables in runs/shield/ are well formed and calibrated."""
import numpy as np
import pytest

pytest.importorskip("mujoco")
from g1_wind import shield

TABLES = sorted(shield.CACHE.glob("*.npz"))


def test_cache_folder_has_the_standing_table():
    assert shield.cache_path("down", 0.0).exists()
    assert shield.cache_path("down", 0.0, model="12dof").name == "12dof.npz"
    assert shield.cache_path("bent", 10.0).name == "bent_w+10.npz"
    assert shield.cache_path("down", -10.0).name == "down_w-10.npz"


@pytest.mark.parametrize("path", TABLES, ids=[p.stem for p in TABLES])
def test_table(path):
    z = np.load(path)
    n_ang, n_part = z["frac"].shape
    assert np.array_equal(z["angles"], shield.ANGLES)
    assert n_ang == len(shield.ANGLES)
    assert len(z["names"]) == n_part
    # visible fraction of each part is a fraction (a few entries reach 1.004 from pixel rounding)
    assert z["frac"].min() >= 0.0 and z["frac"].max() <= 1.01
    # shielding only removes drag, and the calibration puts the mean drag coefficient on target
    assert np.all(z["cd_shielded"] <= z["cd_raw"] + 1e-9)
    assert float(z["scale"]) * z["cd_shielded"].mean() == pytest.approx(shield.CD_TARGET)
    assert float(z["cd_target"]) == pytest.approx(shield.CD_TARGET)


def test_get_reads_the_cache_without_building():
    t = shield.get("down", 0.0, build=False)
    assert t["frac"].shape[0] == 36
    with pytest.raises(FileNotFoundError):
        shield.get("no_such_pose", 0.0, build=False)

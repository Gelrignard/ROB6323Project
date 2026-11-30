"""The JAX drag port reproduces the stored CPU reference forces, and the gust model keeps its constants."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jp

from g1_wind import wind_mjx
from g1_wind.wind_mjx import DragModel, dryden_step, wind_velocity

REF = wind_mjx.HERE / "drag_reference.npz"


def test_dryden_constants():
    assert wind_mjx.L_U == pytest.approx(23.1, abs=0.1)
    assert wind_mjx.L_V == pytest.approx(wind_mjx.L_U / 2)
    assert wind_mjx.SIGMA_RATIO == pytest.approx(0.196, abs=0.001)


def test_wind_velocity_direction_and_gust_switch():
    d = jp.array([0.0, 1.0, 0.0])
    gust = jp.array([2.0, 3.0])
    assert np.allclose(wind_velocity(10.0, d, gust, False), [0.0, 10.0, 0.0])
    assert np.allclose(wind_velocity(10.0, d, gust, True), [-3.0, 12.0, 0.0])
    # the along-wind speed never goes negative
    assert np.allclose(wind_velocity(1.0, d, jp.array([-5.0, 0.0]), True), [0.0, 0.0, 0.0])


def test_dryden_step_is_finite_and_scales_with_mean_wind():
    key = jax.random.PRNGKey(0)
    s, (gu, gv) = dryden_step(jp.ones(3), 10.0, 0.004, key)
    s2, (gu2, gv2) = dryden_step(jp.ones(3), 20.0, 0.004, key)
    assert s.shape == (3,) and np.all(np.isfinite(s))
    assert np.isfinite(gu) and np.isfinite(gv)
    assert not np.allclose([gu, gv], [gu2, gv2])


def test_jax_drag_matches_cpu_reference():
    """Check 1 of verify_drag.py on every stored case: same kinematics, forces agree to rounding."""
    R = np.load(REF)
    dm = DragModel(list(R["body_names"]))
    f = jax.jit(dm.xfrc)
    worst_f = worst_m = 0.0
    for i in range(len(R["force"])):
        x = f(jp.array(R["xpos"][i]), jp.array(R["xmat"][i].reshape(-1, 3, 3)), jp.array(R["xipos"][i]),
              jp.array(R["cvel"][i]), jp.array(R["subtree_com"][i]), jp.array(R["wind"][i]),
              R["profile"][i] == "log", jp.array(R["qpos"][i][3:7]))
        F = np.asarray(x[:, :3].sum(0))
        M = np.asarray((jp.cross(jp.array(R["xipos"][i]) - jp.array(R["xpos"][i][1]), x[:, :3]) + x[:, 3:]).sum(0))
        worst_f = max(worst_f, np.linalg.norm(F - R["force"][i]) / max(np.linalg.norm(R["force"][i]), 1e-9))
        worst_m = max(worst_m, np.linalg.norm(M - R["moment"][i]) / max(np.linalg.norm(R["moment"][i]), 1e-9))
    assert worst_f < 1e-3
    assert worst_m < 1e-3


def test_drag_model_rejects_a_model_without_the_parts():
    with pytest.raises(ValueError):
        DragModel(["world", "pelvis"])

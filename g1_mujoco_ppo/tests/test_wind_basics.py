"""Constants and helpers of the CPU wind model."""
import pytest

pytest.importorskip("mujoco")
from g1_wind.wind import AIR_DENSITY, AIR_VISCOSITY, beaufort, body_group


def test_air_properties_are_sea_level():
    assert AIR_DENSITY == pytest.approx(1.225)
    assert AIR_VISCOSITY == pytest.approx(1.8e-5)


def test_beaufort_names_at_the_limits():
    assert beaufort(0.0) == "calm"
    assert beaufort(5.0) == "breeze"
    assert beaufort(17.2) == "gale"            # limits are exclusive
    assert beaufort(32.6) == "violent storm"
    assert beaufort(32.7) == "hurricane"
    assert beaufort(60.0) == "hurricane"


def test_body_groups():
    assert body_group("left_knee_link") == "legs"
    assert body_group("right_ankle_roll_link") == "legs"
    assert body_group("left_shoulder_pitch_link") == "arms"
    assert body_group("right_wrist_yaw_link") == "arms"
    assert body_group("torso_link") == "torso+head"
    assert body_group("pelvis") == "torso+head"

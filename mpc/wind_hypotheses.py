"""Wind assumptions for internal MPC rollouts in world-frame XY coordinates."""

from types import SimpleNamespace

import mujoco
import numpy as np

from sim_env.wind import aerodynamic_force


# Independent fixed assumptions of the planner's lumped drag model.
TORSO_DRAG = SimpleNamespace(air_density_kg_m3=1.225, drag_coefficient=1., projected_area_m2=.25)


def sample_hypotheses(rng, speeds):
    angles = rng.uniform(0., 2 * np.pi, size=3)
    wind = speeds[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    return np.stack((wind, -wind), axis=1).reshape(6, 2)


def torso_forces(model, data, torso, winds):
    """Freeze the drag on the torso CoM at its observed world-frame velocity."""
    jacobian = np.zeros((3, model.nv))
    mujoco.mj_jacBodyCom(model, data, jacobian, None, torso)
    return aerodynamic_force(winds, jacobian[:2] @ data.qvel, TORSO_DRAG)


def wind_rollout_inputs(controls, model, torso, forces):
    """Pack CTRL and XFRC_APPLIED, one batch row per (candidate, wind) pair."""
    candidates, ticks, nu = controls.shape
    width = nu + 6 * model.nbody
    packed = np.zeros((candidates, len(forces), ticks, width))
    packed[..., :nu] = controls[:, None]
    begin = nu + 6 * torso
    packed[..., begin:begin + 2] = forces[None, :, None, :]
    return packed.reshape(-1, ticks, width)


def pelvis_terminations(end_states, floor_bounds):
    """Physical termination checks on post-control states, including the terminal state.

    FULLPHYSICS is time, qpos, qvel for this free-base G1 without activations.
    The free joint directly gives the pelvis world xyz and unit quaternion.
    """
    pelvis = end_states[..., 1:4]
    roll_pitch = end_states[..., 5:7]  # x,y of the (w,x,y,z) quaternion
    upright = 1 - 2 * np.sum(roll_pitch**2, axis=-1)
    falls = np.any((pelvis[..., 2] < .45) | (upright < .5), axis=1)
    lower, upper = floor_bounds
    exits = np.any((pelvis[..., :2] < lower) | (pelvis[..., :2] > upper), axis=(1, 2))
    return falls, exits

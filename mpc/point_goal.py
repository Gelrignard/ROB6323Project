"""Direct pelvis-to-goal and actuator-work objective from the original point-goal pilot."""

from dataclasses import replace

import numpy as np

from sim_env.g1_replay import G1Replay
from .reference import _straight_gait


def pilot_reset_pose(reference):
    """Both original pilots start from the four-second gait's first IK pose."""
    if reference.config.duration == 4.:
        return reference.initial_qpos.copy()
    gait = _straight_gait(replace(reference.config, duration=4.), reference.profile)
    sample = gait.sample(0.)
    ik = G1Replay(com_height=gait.config.com_height)
    ik.set_state(sample["com_ref"], sample["feet"], 0., sample["cop_ref"])
    return ik.data.qpos.copy()


class PointGoalWork:
    def __init__(self, model, offset, work_weight):
        self.offset = np.asarray(offset, dtype=float)
        self.work_weight = float(work_weight)
        if self.offset.shape != (2,) or not np.all(np.isfinite(self.offset)):
            raise ValueError("point_goal_work requires a finite world-frame goal_offset in metres")
        if not np.isfinite(self.work_weight) or self.work_weight < 0.:
            raise ValueError("work_weight must be finite and nonnegative")
        first_actuator = model.actuator(0).name
        first_force = int(model.sensor(f"actuatorfrc_{first_actuator}").adr[0])
        first_speed = int(model.sensor(f"actuatorvel_{first_actuator}").adr[0])
        self.force_slice = slice(first_force, first_force + model.nu)
        self.speed_slice = slice(first_speed, first_speed + model.nu)

    def set_origin(self, qpos):
        self.goal_xy = qpos[:2] + self.offset
        self.height = float(qpos[2])

    def cost(self, end_states, sensors):
        """Endpoint posture/distance at control rate; absolute actuator power at physics rate."""
        pelvis = end_states[..., 1:4]
        quat = end_states[..., 4:8]
        upright = 1. - 2. * (quat[..., 1]**2 + quat[..., 2]**2)
        dist_sq = np.sum((pelvis[..., :2] - self.goal_xy)**2, axis=-1) / .50**2
        height_cost = .65 * ((pelvis[..., 2] - self.height) / .10)**2
        tilt_cost = .40 * (1. - upright) / (1. - np.cos(np.deg2rad(15.)))
        fall_cost = 100. * ((pelvis[..., 2] < .45) | (upright < .5))
        power = np.abs(sensors[..., self.force_slice] * sensors[..., self.speed_slice]).sum(axis=-1)
        cost = (dist_sq + height_cost + tilt_cost + fall_cost).mean(axis=1)
        cost += 3. * dist_sq[:, -1] + self.work_weight * power.mean(axis=1) / 75.
        return cost

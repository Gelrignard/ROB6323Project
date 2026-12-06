"""Kinematic walking references for a full-order predictive controller.

These trajectories guide the optimizer; they are never imposed on the plant.
The lateral CoM sway is a bounded LIP reference, and inverse kinematics maps
its planted/swinging feet onto G1 joints. Actual motion must still result from
MuJoCo actuation and contacts. No learned policy or state-reset gait is used.
"""

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from sim_env.g1_model import get_g1_profile, load_g1_model
from sim_env.g1_replay import G1Replay
from sim_env.gait import GaitConfig, WalkingReference


@dataclass(frozen=True)
class ReferenceConfig:
    duration: float = 8.0
    sample_dt: float = .02
    preview_padding: float = 1.5
    speed: float = .18
    step_duration: float = .65
    walk_start: float = .7
    double_support_fraction: float = .3
    swing_height: float = .04
    com_lowering: float = .04
    start_xy: tuple = (1., 5.)

    def __post_init__(self):
        positive = (self.duration, self.sample_dt, self.preview_padding,
                    self.speed, self.step_duration, self.swing_height)
        if not all(np.isfinite(x) and x > 0 for x in positive):
            raise ValueError("reference times, speed and swing height must be positive")
        if not 0 < self.double_support_fraction < 1 or not 0 <= self.com_lowering <= .1:
            raise ValueError("invalid support fraction or CoM lowering")
        if not np.isfinite(self.walk_start) or self.walk_start < 0:
            raise ValueError("walk_start must be nonnegative")
        if np.asarray(self.start_xy).shape != (2,) or not np.all(np.isfinite(self.start_xy)):
            raise ValueError("start_xy must be a finite pair")


def _straight_gait(cfg, profile):
    horizon = cfg.duration + cfg.preview_padding
    n_steps = max(2, math.ceil((horizon - cfg.walk_start) / cfg.step_duration))
    return WalkingReference(GaitConfig(
        start_x=cfg.start_xy[0], start_y=cfg.start_xy[1],
        forward_speed=cfg.speed, walk_start=cfg.walk_start,
        step_duration=cfg.step_duration, n_steps=n_steps,
        double_support_fraction=cfg.double_support_fraction,
        step_width=profile.step_width, foot_half_length=profile.sole_half_length,
        foot_half_width=profile.sole_half_width, swing_height=cfg.swing_height,
        com_height=profile.com_height-cfg.com_lowering,
        duration=cfg.walk_start + (n_steps + 1.5) * cfg.step_duration))


class G1WalkingReference:
    """Precompute a finite straight walking reference with a smooth startup.

    Construction performs IK on a separate model. ``sample`` and ``batch``
    only interpolate arrays; neither modifies the physical environment.
    ``initial_qpos`` may initialize the plant once before an experiment.
    ``joint_targets`` follow the model's actual actuator order in radians.
    """

    def __init__(self, config=None, model=None, **kwargs):
        if config is not None and kwargs:
            raise ValueError("provide config or keyword settings, not both")
        self.config = config or ReferenceConfig(**kwargs)
        self.model = load_g1_model() if model is None else model
        self.profile = get_g1_profile(self.model)
        cfg = self.config
        horizon = cfg.duration + cfg.preview_padding
        self.gait = _straight_gait(cfg, self.profile)
        self.times = np.arange(0., horizon + cfg.sample_dt * .5, cfg.sample_dt)
        self.times = np.append(self.times, horizon) if self.times[-1] < horizon else self.times
        ik = G1Replay(com_height=self.gait.config.com_height)
        qpos, feet, com, stance, cop = [], [], [], [], []
        for t in self.times:
            sample = self.gait.sample(float(t))
            ik.set_state(sample["com_ref"], sample["feet"], float(t), sample["cop_ref"])
            qpos.append(ik.data.qpos.copy())
            feet.append(sample["feet"])
            com.append([sample["com_ref"][0], sample["com_ref"][2], self.gait.config.com_height])
            stance.append([side in sample["stance_feet"] for side in (0, 1)])
            cop.append(sample["cop_ref"])
        self.qpos = np.asarray(qpos)
        self.feet = np.asarray(feet)
        self.com = np.asarray(com)
        self.stance = np.asarray(stance, dtype=bool)
        self.cop = np.asarray(cop)
        self.qvel = np.zeros((len(self.times), self.model.nv))
        for i in range(len(self.times)):
            lo, hi = max(0, i - 1), min(len(self.times) - 1, i + 1)
            mujoco.mj_differentiatePos(self.model, self.qvel[i], self.times[hi] - self.times[lo],
                                     self.qpos[lo], self.qpos[hi])
        self.com_velocity = np.gradient(self.com, self.times, axis=0)
        self.joint_ids = self.model.actuator_trnid[:, 0].astype(int)
        self.joint_qpos_indices = self.model.jnt_qposadr[self.joint_ids].astype(int)
        self.joint_dof_indices = self.model.jnt_dofadr[self.joint_ids].astype(int)
        self.joint_targets = self.qpos[:, self.joint_qpos_indices].copy()
        self.initial_qpos = self.qpos[0].copy()
        self.initial_qvel = self.qvel[0].copy()
        self.ik_diagnostics = ik.diagnostics()

    def _interpolate(self, values, times):
        times = np.asarray(times, dtype=float)
        original_shape = times.shape
        flat = values.reshape(len(self.times), -1)
        columns = [np.interp(times.reshape(-1), self.times, flat[:, i]) for i in range(flat.shape[1])]
        return np.asarray(columns).T.reshape((*original_shape, *values.shape[1:]))

    def batch(self, times):
        times = np.asarray(times, dtype=float)
        if not np.all(np.isfinite(times)) or np.any(times < 0) or np.any(times > self.times[-1] + 1e-8):
            raise ValueError("reference sample time lies outside its precomputed horizon")
        lower_indices = np.clip(np.searchsorted(self.times, times, side="right") - 1, 0, len(self.times) - 1)
        return {"qpos": self._interpolate(self.qpos, times),
                "qvel": self._interpolate(self.qvel, times),
                "joint_targets": self._interpolate(self.joint_targets, times),
                "com": self._interpolate(self.com, times),
                "com_velocity": self._interpolate(self.com_velocity, times),
                "feet": self._interpolate(self.feet, times),
                "stance": self.stance[lower_indices].copy(),
                "cop": self._interpolate(self.cop, times)}

    def sample(self, time):
        return self.batch(float(time))

    def metadata(self):
        return {"kind": "kinematic objective and warm-start prior only",
                "source": "bounded LIP CoM + alternating foot references + full G1 IK",
                "plant_state_prescribed": False,
                "sample_dt_s": self.config.sample_dt,
                "speed_mps": self.config.speed,
                "step_duration_s": self.config.step_duration,
                "swing_height_m": self.config.swing_height,
                "com_height_m": self.gait.config.com_height,
                "ik": self.ik_diagnostics}


def _rotate(xy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray(xy) @ np.array([[c, s], [-s, c]])


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x**3 * (10.0 - 15.0 * x + 6.0 * x * x)


def _angle(x):
    return np.arctan2(np.sin(x), np.cos(x))


@dataclass
class _Step:
    feet: np.ndarray
    foot_yaw: np.ndarray
    landing: np.ndarray
    yaw: float
    next_yaw: float
    stride_ratio: float
    hold: bool
    com_correction: np.ndarray
    prior_cop: np.ndarray
    lateral_lean_m: float = 0.


class GoalSteeringReference:
    """Replan the next touchdown from measured pose/sole XY at support changes.

    Stance is scheduled. Its anchor is the observed sole position at the
    start of the step. Look-ahead steps assume their planned touchdowns are
    realized until another measurement arrives. All IK runs on a separate model.
    The first observation at reset time anchors the goal offset in world
    axes and aligns the standing gait to the measured pelvis yaw and soles.
    Pure preview and mid-gait attachment use the nominal initial pose.
    """

    def __init__(
        self,
        config=None,
        model=None,
        *,
        goal_offset=(1.0, 0.0),
        goal_radius=0.1,
        max_turn_per_step=0.12,
        step_width_m=None,
        lateral_recovery_gain=0.,
        max_lateral_step_adjustment_m=.10,
        force_lean_gain=0.,
        **kwargs,
    ):
        if config is not None and kwargs:
            raise ValueError("provide config or keyword settings, not both")
        self.config = config or ReferenceConfig(**kwargs)
        self.model = load_g1_model() if model is None else model
        self.profile = get_g1_profile(self.model)
        self.gait = _straight_gait(self.config, self.profile)
        offset = np.asarray(goal_offset, dtype=float)
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("goal_offset must be a finite pair in world meters")
        if not np.isfinite(goal_radius) or goal_radius <= 0:
            raise ValueError("goal_radius must be positive and finite")
        if not np.isfinite(max_turn_per_step) or not 0 < max_turn_per_step <= np.pi:
            raise ValueError("max_turn_per_step must be in (0, pi]")
        self.goal_radius = float(goal_radius)
        self.max_turn_per_step = float(max_turn_per_step)
        # Change touchdowns only. Startup uses the same measured home geometry.
        self.step_width_m = self.profile.step_width if step_width_m is None else float(step_width_m)
        self.lateral_recovery_gain = float(lateral_recovery_gain)
        self.max_lateral_step_adjustment_m = float(max_lateral_step_adjustment_m)
        self.force_lean_gain = float(force_lean_gain)
        if not 2 * self.profile.sole_half_width <= self.step_width_m <= .45:
            raise ValueError("step_width_m must fit between one sole width and 0.45 m")
        if not all(np.isfinite(x) and x >= 0 for x in (self.lateral_recovery_gain,
                    self.max_lateral_step_adjustment_m, self.force_lean_gain)):
            raise ValueError("Lateral recovery gains and step adjustment must be finite and nonnegative")
        self._omega = math.sqrt(self.gait.config.gravity / self.gait.config.com_height)
        self._end = self.config.duration + self.config.preview_padding
        self._ik = G1Replay(com_height=self.gait.config.com_height)
        # The compiled sole sites initially inherit the body's rotation.
        # Let the IK-only model use the changing site quaternions below.
        self._ik.model.site_sameframe[list(self._ik.sole_site_ids)] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
        initial = self.gait.sample(0.0)
        self._ik.set_state(initial["com_ref"], initial["feet"], 0.0, initial["cop_ref"])
        self.initial_qpos = self._ik.data.qpos.copy()
        self._ik_seed = self._ik._variables.copy()
        self._nominal_soles = self._ik.data.site_xpos[list(self._ik.sole_site_ids), :2].copy()
        self._initial_com = initial["com_ref"][[0, 2]].copy()
        self._goal_offset = offset.copy()
        self._starts_in_goal = np.linalg.norm(offset) <= self.goal_radius
        self.joint_qpos_indices = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]].astype(int)
        self.reset()

    def reset(self):
        self._steps = []
        self._cache = {}
        self._observed_event = -1
        self._first_observation = True
        self._start_anchor = None
        self._force_xy = np.zeros(2)
        self._pelvis_offset = self.initial_qpos[:2] - self.gait.initial_feet[:, :2].mean(axis=0)
        self.goal_xy = self.initial_qpos[:2] + self._goal_offset
        self._ik._variables = self._ik_seed.copy()
        self._ik._cached_variables = None
        self._ik._initialized = True
        self._ik.last_report = None
        self._ik.max_foot_error = self._ik.max_com_error = self._ik.max_orientation_error = 0.0
        self._ik.solved_frames = 0
        self._approximate_frames = 0

    def _event(self, time):
        return max(-1, math.floor((time - self.config.walk_start) / self.config.step_duration + 1e-9))

    def _start(self, index):
        return self.config.walk_start + index * self.config.step_duration

    def _targets(self, step, index, time):
        cfg = self.config
        phase = np.clip((time - self._start(index)) / cfg.step_duration, 0.0, 1.0)
        stance = index % 2
        swing = 1 - stance
        ds = cfg.double_support_fraction
        swing_phase = np.clip((phase - ds) / (1.0 - ds), 0.0, 1.0)
        move = _smooth(swing_phase)
        yaw = step.yaw + _smooth(phase) * (step.next_yaw - step.yaw)
        feet = np.column_stack((step.feet.copy(), [0.0, 0.0]))
        foot_yaw = step.foot_yaw.copy()
        planted = np.array([True, True])
        midpoint = step.feet.mean(axis=0)
        if step.hold:
            cop = step.prior_cop + _smooth(phase) * (midpoint - step.prior_cop)
            com = midpoint.copy()
        else:
            feet[swing, :2] += move * (step.landing - step.feet[swing])
            feet[swing, 2] = cfg.swing_height * 16.0 * swing_phase**2 * (1.0 - swing_phase) ** 2
            foot_yaw[swing] += move * _angle(step.next_yaw - foot_yaw[swing])
            planted[swing] = phase < ds or phase >= 1.0
            cop = step.prior_cop + _smooth(phase / ds) * (step.feet[stance] - step.prior_cop)
            template = self.gait.sample(time)
            # Preserve the bounded straight-gait sway relative to the two feet.
            offset = template["com_ref"][[0, 2]] - template["feet"][:, :2].mean(axis=0)
            offset[0] *= step.stride_ratio
            if step.lateral_lean_m:
                offset[1] += step.lateral_lean_m
            com = feet[:, :2].mean(axis=0) + _rotate(offset, yaw)
        com += (1.0 - _smooth(phase)) * step.com_correction
        return com, feet, foot_yaw, yaw, planted, cop

    def _standing_targets(self, time):
        template = self.gait.sample(time)
        com = self._initial_com if self._starts_in_goal else template["com_ref"][[0, 2]]
        feet, cop, yaw = template["feet"], template["cop_ref"], 0.0
        if self._start_anchor is not None:
            pelvis_xy, yaw, sole_xy = self._start_anchor
            com = pelvis_xy + _rotate(com - self.initial_qpos[:2], yaw)
            feet = np.column_stack((sole_xy, feet[:, 2]))
            cop = sole_xy.mean(axis=0)
        return com, feet, np.full(2, yaw), yaw, np.ones(2, dtype=bool), cop

    def _append_step(self, measured=None, pelvis_velocity_xy=None):
        index = len(self._steps)
        start = self._start(index)
        if index:
            prev = self._steps[-1]
            last_com, feet, foot_yaw, yaw, _, cop = self._targets(prev, index - 1, start)
            starts = feet[:, :2]
        else:
            last_com, feet, foot_yaw, yaw, _, cop = self._standing_targets(start)
            starts = feet[:, :2]
        pelvis = starts.mean(axis=0) + _rotate(self._pelvis_offset, yaw)
        observed_yaw = yaw
        if measured is not None:
            pelvis, observed_yaw, starts = measured
        delta = self.goal_xy - pelvis
        distance = np.linalg.norm(delta)
        # A preview cannot release an observed hold. The next actual support
        # transition can restart walking if the measured pelvis left the disk.
        hold = distance <= self.goal_radius or (measured is None and index > 0 and self._steps[-1].hold)
        heading = yaw
        stride = 0.0
        if not hold:
            bearing = np.arctan2(delta[1], delta[0])
            limit = self.max_turn_per_step
            aim = observed_yaw + np.clip(_angle(bearing - observed_yaw), -limit, limit)
            heading += np.clip(_angle(aim - yaw), -limit, limit)
            stride = min(self.gait.step_length, distance) * max(0.0, np.cos(_angle(bearing - heading)))
        stance = index % 2
        side = -1 if stance == 0 else 1
        width = self.step_width_m
        lean = 0.
        if not hold and (self.lateral_recovery_gain or self.force_lean_gain):
            lateral = np.array([-np.sin(heading), np.cos(heading)])
            # Under a steady horizontal push, the LIP capture location shifts
            # downwind by F/(m*omega^2), or the equilibrium CoM shifts upwind
            # by the same amount for fixed feet.
            push_offset = (self._force_xy @ lateral) / (self.profile.mass * self._omega**2)
            if self.lateral_recovery_gain and pelvis_velocity_xy is not None:
                nominal_velocity = self.gait.sample(start)["com_ref"][3]
                excess_velocity = pelvis_velocity_xy @ lateral - nominal_velocity
                correction = self.lateral_recovery_gain * (excess_velocity / self._omega + push_offset)
                correction = np.clip(correction, -self.max_lateral_step_adjustment_m,
                                      self.max_lateral_step_adjustment_m)
                width = np.clip(width + side * correction, 2 * self.profile.sole_half_width, .45)
            # Bound the lean target to half the nominal stance width.
            lean = float(np.clip(-self.force_lean_gain * push_offset, -.5 * width, .5 * width))
        width *= side
        landing = starts[stance] + _rotate([stride, width], heading)
        step = _Step(
            starts.copy(),
            foot_yaw.copy(),
            landing,
            yaw,
            heading,
            stride / self.gait.step_length,
            hold,
            np.zeros(2),
            cop.copy(),
            lean,
        )
        raw_com = self._targets(step, index, start)[0]
        step.com_correction = last_com - raw_com
        self._steps.append(step)

    def update(self, time, actual_pelvis_xy, actual_yaw, actual_feet_xy, *,
               pelvis_velocity_xy=(0., 0.), inferred_force_xy=(0., 0.)):
        xy = np.asarray(actual_pelvis_xy, dtype=float)
        feet = np.asarray(actual_feet_xy, dtype=float)
        if (
            not np.isfinite(time)
            or not 0 <= time <= self._end + 1e-8
            or xy.shape != (2,)
            or feet.shape != (2, 2)
            or not np.isfinite(xy).all()
            or not np.isfinite(feet).all()
            or not np.isfinite(actual_yaw)
        ):
            raise ValueError("expected a valid observation time, pelvis XY/yaw and two sole XY positions")
        if self._first_observation:
            self._first_observation = False
            if time == 0:
                self.goal_xy = xy + self._goal_offset
                nominal = (
                    np.array_equal(xy, self.initial_qpos[:2])
                    and actual_yaw == 0
                    and np.allclose(feet, self._nominal_soles, atol=1e-10, rtol=0)
                )
                if not nominal:
                    self._start_anchor = (xy.copy(), float(actual_yaw), feet.copy())
                    self._pelvis_offset = _rotate(xy - feet.mean(axis=0), -actual_yaw)
                    # A caller may have requested a preview before providing
                    # the first measurement. Those steps use the nominal frame.
                    self._steps.clear()
                    self._cache.clear()
        index = self._event(time)
        if index <= self._observed_event:
            return
        velocity, force = np.asarray(pelvis_velocity_xy, dtype=float), np.asarray(inferred_force_xy, dtype=float)
        if velocity.shape != (2,) or force.shape != (2,) or not np.isfinite([velocity, force]).all():
            raise ValueError("Expected finite world XY pelvis velocity and inferred force")
        while len(self._steps) < index:
            self._append_step()
        del self._steps[index:]
        self._force_xy = force.copy()
        self._append_step((xy, float(actual_yaw), feet), velocity)
        self._observed_event = index
        self._cache = {t: row for t, row in self._cache.items() if self._event(t) < index}

    def _pose(self, time):
        time = round(float(time), 9)
        if time in self._cache:
            return self._cache[time]
        index = self._event(time)
        if index < 0:
            com, feet, foot_yaw, yaw, planted, cop = self._standing_targets(time)
        else:
            while len(self._steps) <= index:
                self._append_step()
            com, feet, foot_yaw, yaw, planted, cop = self._targets(self._steps[index], index, time)
        # Solve in a pelvis-aligned frame. Counter-rotate the IK-only sole
        # sites so its flat-site constraint produces each planted foot's yaw.
        # These site transforms do not change robot geometry or dynamics.
        ik = self._ik
        rel = -(foot_yaw - yaw) / 2.0
        ik.model.site_quat[list(ik.sole_site_ids)] = np.column_stack(
            (np.cos(rel), np.zeros((2, 2)), np.sin(rel))
        )
        ik._cached_variables = None
        local_feet = feet.copy()
        local_feet[:, :2] = _rotate(feet[:, :2] - com, -yaw)
        ik.last_report = None
        try:
            ik.set_state(np.zeros(4), local_feet, time, np.zeros(2))
        except RuntimeError:
            # A disturbed measured stance can put a requested pose outside
            # the leg limits. Use the bounded solver's achieved pose consistently.
            if ik.last_report is None or ik.last_report.success:
                raise
            self._approximate_frames += 1
            feet = ik.data.site_xpos[list(ik.sole_site_ids)].copy()
            feet[:, :2] = _rotate(feet[:, :2], yaw) + com
        qpos = ik.data.qpos.copy()
        qpos[:2] = _rotate(qpos[:2], yaw) + com
        qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        actual_com = ik.data.subtree_com[ik.root_body_id].copy()
        actual_com[:2] = _rotate(actual_com[:2], yaw) + com
        row = dict(
            qpos=qpos,
            com=actual_com,
            joint_targets=qpos[self.joint_qpos_indices],
            feet=feet,
            yaw=yaw,
            stance=planted,
            cop=cop,
        )
        self._cache[time] = row
        return row

    def batch(self, times):
        times = np.asarray(times, dtype=float)
        if not np.isfinite(times).all() or np.any(times < 0) or np.any(times > self._end + 1e-8):
            raise ValueError("reference times lie outside the preview")
        if times.size == 0:
            return {
                key: np.empty(times.shape + np.shape(value), dtype=np.asarray(value).dtype)
                for key, value in self.sample(0.0).items()
            }
        rows = []
        for t in times.reshape(-1):
            lo, hi = max(0.0, t - self.config.sample_dt), min(self._end, t + self.config.sample_dt)
            row = self._pose(t)
            before, after = self._pose(lo), self._pose(hi)
            velocity = np.zeros(self.model.nv)
            mujoco.mj_differentiatePos(self.model, velocity, hi - lo, before["qpos"], after["qpos"])
            rows.append(dict(row, qvel=velocity, com_velocity=(after["com"] - before["com"]) / (hi - lo)))
        return {
            name: np.stack([row[name] for row in rows]).reshape(times.shape + np.shape(value))
            for name, value in rows[0].items()
        }

    def sample(self, time):
        return self.batch(float(time))

    def metadata(self):
        return {
            "kind": "goal-directed alternating touchdown references",
            "source": "measured sole anchors, bounded heading and step length, bounded LIP sway, articulated IK",
            "goal_xy_m": self.goal_xy.tolist(),
            "goal_radius_m": self.goal_radius,
            "max_turn_per_step_rad": self.max_turn_per_step,
            "step_width_m": self.step_width_m,
            "lateral_recovery_gain": self.lateral_recovery_gain,
            "max_lateral_step_adjustment_m": self.max_lateral_step_adjustment_m,
            "force_lean_gain": self.force_lean_gain,
            "speed_mps": self.config.speed,
            "step_duration_s": self.config.step_duration,
            "com_height_m": self.gait.config.com_height,
            "sample_dt_s": self.config.sample_dt,
            "swing_height_m": self.config.swing_height,
            "plant_state_prescribed": False,
            "ik": self._ik.diagnostics(),
            "approximated_ik_frames": self._approximate_frames,
        }

"""Infer a horizontal equivalent torso push from observed G1 motion and its last command."""

from collections import deque
from dataclasses import dataclass

import mujoco
import mujoco.rollout
import numpy as np

from .wind_hypotheses import wind_rollout_inputs


@dataclass(frozen=True)
class ForceEstimate:
    center_N: np.ndarray
    radius_N: float
    intervals: int
    unconstrained_N: np.ndarray
    weighted_velocity_rms: float | None
    weakest_sensitivity_per_N: float | None

    def hypotheses(self, zero_center=False, upper_gain=1.):
        """Six equal-weight forecasts; optionally extend one along the inferred push."""
        if not np.isfinite(upper_gain) or upper_gain < 1.:
            raise ValueError("force_upper_gain must be finite and at least one")
        unit = np.array([[1., 0.], [.5, np.sqrt(.75)], [-.5, np.sqrt(.75)]])
        directions = np.concatenate((unit, -unit))
        offsets = self.radius_N * directions
        if zero_center:
            return offsets
        forces = offsets + self.center_N
        magnitude = np.linalg.norm(self.center_N)
        if upper_gain > 1. and magnitude > 0.:
            direction = self.center_N / magnitude
            # Keep the other five grid points around the fitted center. The
            # upper forecast acts along the push, including radial uncertainty.
            index = np.argmax(directions @ direction)
            forces[index] = (upper_gain * magnitude + self.radius_N) * direction
        return forces

    def diagnostics(self):
        return dict(center_xy_N=self.center_N.tolist(), unconstrained_center_xy_N=self.unconstrained_N.tolist(),
                    radius_N=self.radius_N, intervals=self.intervals,
                    weighted_velocity_rms=self.weighted_velocity_rms,
                    weakest_sensitivity_per_N=self.weakest_sensitivity_per_N)


class ForceObserver:
    """Fit a constant world-frame torso push to the latest five control intervals.

    Input is two state estimates and the joint-position target applied between them.
    Five private, contact-aware simulations from the earlier state approximate the
    next generalized velocity and its two horizontal force derivatives.
    """

    window = 5
    probe_N = 4.
    center_limit_N = 40.
    prior_scale_N = 25.
    min_radius_N = 1.5
    max_radius_N = 15.

    def __init__(self, model, control_dt=.02):
        self.model = model
        self.control_dt = float(control_dt)
        if not np.isfinite(self.control_dt) or self.control_dt <= 0:
            raise ValueError("control_dt must be finite and positive")
        self.substeps = round(self.control_dt / model.opt.timestep)
        if self.substeps < 1 or not np.isclose(self.substeps * model.opt.timestep, self.control_dt, rtol=0., atol=1e-10):
            raise ValueError("control_dt must be an integer multiple of the observer model timestep")
        if mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS) != 1 + model.nq + model.nv:
            raise ValueError("observer requires G1 time, positions and velocities as complete physics state")
        self.torso = model.body("torso_link").id
        self.data = mujoco.MjData(model)
        self.rollout = mujoco.rollout.Rollout(nthread=0)
        # Fixed residual scales put m/s base motion and rad/s joint motion on
        # comparable footing. These are model-error scales, not sensor noise measurements.
        self.velocity_scale = np.r_[[.003] * 3, [.012] * 3, [.025] * (model.nv - 6)]
        self.history = deque(maxlen=self.window)
        self.reset()

    def reset(self):
        self.history.clear()
        self.last_time = None
        self.estimate = ForceEstimate(np.zeros(2), self.max_radius_N, 0, np.zeros(2), None, None)

    def update(self, previous, applied_target, current):
        model = self.model
        for obs in (previous, current):
            if (not np.isfinite(obs.time) or np.shape(obs.qpos) != (model.nq,) or np.shape(obs.qvel) != (model.nv,)
                    or not np.all(np.isfinite(obs.qpos)) or not np.all(np.isfinite(obs.qvel))):
                raise ValueError("observer requires finite time, G1 qpos and qvel")
        target = np.asarray(applied_target, dtype=float)
        if target.shape != (model.nu,) or not np.all(np.isfinite(target)):
            raise ValueError("applied_target must be a finite joint-position target")
        if not np.isclose(current.time - previous.time, self.control_dt, atol=1e-9, rtol=0.):
            raise ValueError("force observer requires one complete control interval")
        if self.last_time is not None and not np.isclose(previous.time, self.last_time, atol=1e-9, rtol=0.):
            self.reset()

        center = self.estimate.center_N
        probes = center + self.probe_N * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
        target = np.clip(target, *model.actuator_ctrlrange.T)
        commands = np.broadcast_to(target, (1, self.substeps, model.nu))
        controls = wind_rollout_inputs(commands, model, self.torso, probes)
        initial = np.r_[previous.time, previous.qpos, previous.qvel][None]
        spec = int(mujoco.mjtState.mjSTATE_CTRL) | int(mujoco.mjtState.mjSTATE_XFRC_APPLIED)
        states, _ = self.rollout.rollout(model, self.data, initial, controls, control_spec=spec,
                                         initial_warmstart=np.zeros((1, model.nv)))
        end = states[:, -1]
        if not np.isfinite(end).all() or not np.allclose(end[:, 0], current.time, atol=1e-9, rtol=0.):
            # A divergent private probe is not evidence about the plant's disturbance.
            self.reset()
            return self.estimate
        velocity = end[:, 1 + model.nq:]
        derivative = np.column_stack((velocity[1] - velocity[2], velocity[3] - velocity[4])) / (2 * self.probe_N)
        response = current.qvel - velocity[0] + derivative @ center
        self.history.append((derivative / self.velocity_scale[:, None], response / self.velocity_scale))
        self.last_time = current.time
        self.estimate = self._fit()
        return self.estimate

    def _fit(self):
        A = np.concatenate([a for a, _ in self.history])
        b = np.concatenate([v for _, v in self.history])
        eigenvalues, axes = np.linalg.eigh(A.T @ A)
        sensitivity = np.sqrt(max(0., eigenvalues[0]))
        regularized = eigenvalues + 1. / self.prior_scale_N**2
        projected = axes.T @ (A.T @ b)
        raw = axes @ (projected / regularized)
        center = raw
        if np.linalg.norm(raw) > self.center_limit_N:
            # Solve the two-dimensional norm-constrained ridge problem.
            lo, hi = 0., np.linalg.norm(projected) / self.center_limit_N
            for _ in range(32):
                mid = (lo + hi) / 2
                if np.linalg.norm(projected / (regularized + mid)) > self.center_limit_N:
                    lo = mid
                else:
                    hi = mid
            center = axes @ (projected / (regularized + hi))
        residual = A @ center - b
        rms = float(np.sqrt(np.mean(residual**2)))
        # A weakly visible force direction or poor fit broadens the ring. Its
        # radius is an engineering uncertainty scale, not a calibrated confidence interval.
        radius = 2 * np.sqrt(1 + rms**2) / np.sqrt(regularized[0])
        radius = float(np.clip(radius, self.min_radius_N, self.max_radius_N))
        return ForceEstimate(center.copy(), radius, len(self.history), raw.copy(), rms, float(sensitivity))

    def close(self):
        self.rollout.close()

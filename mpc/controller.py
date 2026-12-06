"""G1 port of DIAL-MPC using native, threaded full-order MuJoCo rollouts.

This is an offline CPU port, with G1-specific motion objectives and a
kinematic warm-start prior. Only the real plant's actuators move the robot.
External loads are unknown: runtime feedback is limited to time/pose/velocity.
"""

import time
import os
import numpy as np
import mujoco
import mujoco.rollout

from sim_env.g1_model import DEFAULT_FLOOR_BOUNDS, get_floor_bounds, load_g1_model
from .reference import G1WalkingReference
from .dial import DialConfig, DIALOptimizer
from .observation import RobotObservation
from .force_observer import ForceObserver
from .point_goal import PointGoalWork, pilot_reset_pose
from .wind_hypotheses import pelvis_terminations, sample_hypotheses, torso_forces, wind_rollout_inputs


class DIALController:
    def __init__(self, env, config=None):
        self.config = dict(config or {})
        c = self.config
        self.objective = c.get("objective", "gait_tracking")
        if self.objective not in ("gait_tracking", "point_goal_work", "drift_tolerant_walking"):
            raise ValueError(f"Unsupported MPC objective: {self.objective}")
        if self.objective == "drift_tolerant_walking":
            if c.get("goal_offset") is None:
                raise ValueError("drift_tolerant_walking requires goal_offset")
            self.min_forward_speed = float(c.get("min_forward_speed_mps", .06))
            if not np.isfinite(self.min_forward_speed) or self.min_forward_speed < 0:
                raise ValueError("min_forward_speed_mps must be finite and nonnegative")
        direct_goal = self.objective == "point_goal_work"
        if direct_goal and c.get("goal_offset") is None:
            raise ValueError("point_goal_work requires goal_offset")
        self.wind_prediction = c.setdefault("wind_prediction", "none")
        self.force_upper_gain = float(c.get("force_upper_gain", 1.))
        if not np.isfinite(self.force_upper_gain) or self.force_upper_gain < 1.:
            raise ValueError("force_upper_gain must be finite and at least one")
        force_modes = ("feedback_force", "zero_center_force")
        if self.wind_prediction not in ("none", "six_hypotheses", *force_modes):
            raise ValueError("Unsupported wind_prediction. Privileged wind input is unsupported.")
        self.action_selection = c.get("action_selection", "weighted_mean")
        if self.action_selection not in ("weighted_mean", "best_sample"):
            raise ValueError("action_selection must be 'weighted_mean' or 'best_sample'")
        if self.wind_prediction == "six_hypotheses":
            self.hypothesis_speeds = np.asarray(c.get("hypothesis_speeds_mps", [2., 6., 10.]), dtype=float)
            if (self.hypothesis_speeds.shape != (3,) or not np.all(np.isfinite(self.hypothesis_speeds))
                    or np.any(self.hypothesis_speeds < 0.)):
                raise ValueError("hypothesis_speeds_mps must contain three finite nonnegative speeds")
            c["hypothesis_speeds_mps"] = self.hypothesis_speeds.tolist()
        self.record_predictions = direct_goal or self.wind_prediction != "none" or self.action_selection == "best_sample"
        self.control_dt, self.physics_dt, self.substeps = env.control_dt, env.physics_dt, env.substeps
        self.command_speed = float(c.get("speed", .18))
        reference_options = dict(duration=float(c.get("duration", 6.)),
            speed=self.command_speed, sample_dt=env.control_dt,
            preview_padding=max(1.5, env.control_dt * int(c.get("horizon_steps", 20)) + .1),
            step_duration=float(c.get("step_duration", .65)),
            walk_start=float(c.get("walk_start", .7)),
            swing_height=float(c.get("swing_height", .04)),
            com_lowering=float(c.get("com_lowering", .04)),
            double_support_fraction=float(c.get("double_support_fraction", .3)))
        self.goal_steering = c.get("goal_offset") is not None and not direct_goal
        if self.goal_steering:
            from .reference import GoalSteeringReference
            offset = np.asarray(c["goal_offset"], dtype=float)
            radius = float(c.get("goal_radius", .10))
            # Radians of nominal heading change allowed in one step.
            max_turn = float(c.get("max_turn_per_step", .12))
            if offset.shape != (2,) or not np.all(np.isfinite(offset)):
                raise ValueError("goal_offset must be a finite world-frame XY pair in meters")
            if not np.isfinite(radius) or radius <= 0:
                raise ValueError("goal_radius must be positive and finite")
            if not np.isfinite(max_turn) or not 0 < max_turn <= np.pi:
                raise ValueError("max_turn_per_step must be in (0, pi] radians")
            c.update(goal_offset=offset.tolist(), goal_radius=radius, max_turn_per_step=max_turn)
            recovery_options = {key: c[key] for key in ("step_width_m", "lateral_recovery_gain",
                                "max_lateral_step_adjustment_m", "force_lean_gain") if key in c}
            self.reference = GoalSteeringReference(**reference_options, goal_offset=offset,
                                                   goal_radius=radius, max_turn_per_step=max_turn, **recovery_options)
        else:
            self.reference = G1WalkingReference(**reference_options)
        self.initial_qpos = pilot_reset_pose(self.reference) if direct_goal else self.reference.initial_qpos.copy()
        floor_bounds = getattr(env, "floor_bounds", None)
        requested_bounds = getattr(env, "requested_floor_bounds", floor_bounds)
        model_options = {"mpc_sensors": True}
        if direct_goal:
            model_options["actuator_power_sensors"] = True
        if requested_bounds is None or np.array_equal(requested_bounds, DEFAULT_FLOOR_BOUNDS):
            self.model = load_g1_model(**model_options)
            # Project experiments can supply a custom floor through the model loader.
            # Reuse that floor when both loaders already produced the same geometry.
            if floor_bounds is not None and not np.allclose(get_floor_bounds(self.model), floor_bounds, rtol=0, atol=1e-12):
                self.model = load_g1_model(**model_options, floor_bounds=floor_bounds)
        else:
            self.model = load_g1_model(**model_options, floor_bounds=floor_bounds)
        self.point_goal = None
        if direct_goal:
            self.name = "DIAL-MPC point goal and absolute mechanical work"
            self.point_goal = PointGoalWork(self.model, c["goal_offset"], c.get("work_weight", .01))
        if self.model.na or self.model.npluginstate:
            raise ValueError("The state-only G1 controller requires no actuator activation or plugin state")
        self.model.opt.timestep = env.physics_dt
        self._torso = self.model.body("torso_link").id
        self._floor_bounds = get_floor_bounds(self.model)
        # Explicitly reproduce the plant's actuator and dynamics parameters.
        for name in ("body_mass", "body_inertia", "geom_friction", "dof_damping",
                     "actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange", "actuator_forcerange"):
            getattr(self.model, name)[:] = getattr(env.model, name)
        self.nthread = max(1, min(int(c.get("threads", 8)), os.cpu_count() or 1))
        self.data = [mujoco.MjData(self.model) for _ in range(self.nthread)]
        mujoco.mj_setConst(self.model, self.data[0])
        self.force_observer = ForceObserver(self.model, self.control_dt) if self.wind_prediction in force_modes else None
        self._observation_data = mujoco.MjData(self.model)
        self.rollout = mujoco.rollout.Rollout(nthread=self.nthread)
        self.active = np.asarray(c.get("active_actuators", list(range(12))), dtype=int)
        if len(set(self.active)) != len(self.active) or np.any(self.active < 0) or np.any(self.active >= self.model.nu):
            raise ValueError("active_actuators must be distinct valid actuator indices")
        self.action_scale = float(c.get("action_scale", .2))
        self.dial_config = DialConfig(samples=int(c.get("samples", 64)),
            horizon_steps=int(c.get("horizon_steps", 20)),
            knot_intervals=int(c.get("knot_intervals", 5)),
            iterations=int(c.get("iterations", 3)), init_iterations=int(c.get("init_iterations", 6)),
            temperature=float(c.get("temperature", .05)), sigma=float(c.get("sigma", .5)),
            horizon_decay=float(c.get("horizon_decay", .9)),
            trajectory_decay=float(c.get("trajectory_decay", .4)),
            freeze_first=bool(c.get("freeze_first", False)))
        self.sensor_slices = {}
        for name in ("left_foot_pos", "right_foot_pos", "left_foot_vel", "right_foot_vel", "com", "com_vel", "torso_quat"):
            sensor = self.model.sensor("mpc_" + name)
            self.sensor_slices[name] = slice(int(sensor.adr[0]), int(sensor.adr[0] + sensor.dim[0]))
        self.weights = {"com_xy": 100., "com_z": 600., "velocity": 8.,
                        "orientation": 500., "foot_xy": 100., "foot_z": 1500.,
                        "joint": 1., "residual": .1, "foot_slip": .25,
                        **c.get("weights", {})}
        if self.objective == "drift_tolerant_walking":
            self.weights.setdefault("swing_foot_xy", .1 * self.weights["foot_xy"])
            self.weights.setdefault("forward_progress", 30.)
            self.weights.setdefault("near_fall", 100.)
            self.weights.setdefault("lateral_capture", 0.)
            if not np.isfinite(self.weights["lateral_capture"]) or self.weights["lateral_capture"] < 0.:
                raise ValueError("lateral_capture weight must be finite and nonnegative")
        self.last_plan_info = {}
        self.reset(seed=0)

    def reset(self, seed=0):
        if self.goal_steering:
            self.reference.reset()
        if self.point_goal is not None:
            self.point_goal.set_origin(self.initial_qpos)
        self.optimizer = DIALOptimizer(len(self.active), self.dial_config, seed=seed)
        self._wind_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
        self._winds = np.zeros((1, 2))
        self._forces = np.zeros((1, 2))
        if self.force_observer is not None:
            self.force_observer.reset()
            self._previous_observation = self._previous_command = None
            self._observer_run_seed = seed
        self.nodes = np.zeros((self.dial_config.knot_intervals + 1, len(self.active)))
        self._first = True
        self.last_plan_info = {}

    def _rollout_cost(self, candidates):
        n = len(candidates)
        horizon = self.dial_config.horizon_steps
        base = self._reference_controls[None, :horizon, :]
        targets = np.broadcast_to(base, (n, horizon, self.model.nu)).copy()
        targets[:, :, self.active] += self.action_scale * candidates[:, :horizon]
        targets = np.clip(targets, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        controls = np.repeat(targets, self.substeps, axis=1)
        control_spec = int(mujoco.mjtState.mjSTATE_CTRL)
        if self.wind_prediction != "none":
            controls = wind_rollout_inputs(controls, self.model, self._torso, self._forces)
            control_spec |= int(mujoco.mjtState.mjSTATE_XFRC_APPLIED)
        states, sensors = self.rollout.rollout(self.model, self.data, self._initial_state[None], controls,
                                              control_spec=control_spec,
                                              initial_warmstart=np.zeros((1, self.model.nv)))
        s = states[:, self.substeps - 1::self.substeps]
        if self.point_goal is not None:
            result = self.point_goal.cost(s, sensors)
        else:
            result = self._tracking_cost(candidates, s, sensors)
        # Divergent rollouts repeat time; they must not become low-cost candidates.
        divergent = np.any(np.diff(states[..., 0], axis=1) <= 0., axis=1)
        result[divergent] = 1e8
        costs = np.nan_to_num(result, nan=1e8, posinf=1e8, neginf=1e8).reshape(n, -1)
        if self.record_predictions:
            falls, exits = pelvis_terminations(s, self._floor_bounds)
            self._wind_outcomes = (costs, falls.reshape(costs.shape), exits.reshape(costs.shape),
                                   divergent.reshape(costs.shape))
        return costs.mean(axis=1) if self.wind_prediction != "none" else costs[:, 0]

    def _tracking_cost(self, candidates, s, sensors):
        # Position sensors describe interval starts; joint states describe interval ends.
        y = sensors[:, ::self.substeps]
        horizon = self.dial_config.horizon_steps
        ref = self._cost_reference
        w = self.weights
        com = y[..., self.sensor_slices["com"]]
        velocity = y[..., self.sensor_slices["com_vel"]]
        feet = np.stack((y[..., self.sensor_slices["left_foot_pos"]], y[..., self.sensor_slices["right_foot_pos"]]), axis=-2)
        footvel = np.stack((y[..., self.sensor_slices["left_foot_vel"]], y[..., self.sensor_slices["right_foot_vel"]]), axis=-2)
        quat = y[..., self.sensor_slices["torso_quat"]]
        drift_tolerant = self.objective == "drift_tolerant_walking"
        if drift_tolerant:
            cost = w["com_z"] * (com[..., 2] - ref["com"][None, :, 2])**2
            cost += w["velocity"] * (velocity[..., 2] - ref["com_velocity"][None, :, 2])**2
        else:
            cost = w["com_xy"] * np.sum((com[..., :2] - ref["com"][None, :, :2])**2, axis=-1)
            cost += w["com_z"] * (com[..., 2] - ref["com"][None, :, 2])**2
            cost += w["velocity"] * np.sum((velocity - ref["com_velocity"][None])**2, axis=-1)
        if self.goal_steering:
            # For a yaw-only target, rotating the quaternion error leaves x²+y²
            # unchanged. The relative z component also accounts for heading.
            half_yaw = .5 * ref["yaw"]
            relative_z = np.cos(half_yaw) * quat[..., 3] - np.sin(half_yaw) * quat[..., 0]
            orientation_error = np.sum(quat[..., 1:3]**2, axis=-1) + relative_z**2
        else:
            orientation_error = np.sum(quat[..., 1:]**2, axis=-1)
        cost += w["orientation"] * orientation_error
        foot_error = feet - ref["feet"][None]
        if drift_tolerant:
            # Keep the gait's foot-to-CoM geometry while allowing the robot as
            # a whole to drift horizontally. The swing foot can take a recovery step.
            com_error_xy = com[..., :2] - ref["com"][None, :, :2]
            relative_error = foot_error[..., :2] - com_error_xy[..., None, :]
            foot_weights = np.where(ref["stance"], w["foot_xy"], w["swing_foot_xy"])
            cost += np.sum(np.sum(relative_error**2, axis=-1) * foot_weights, axis=-1)
        else:
            cost += w["foot_xy"] * np.sum(foot_error[..., :2]**2, axis=(-1, -2))
        cost += w["foot_z"] * np.sum(foot_error[..., 2]**2, axis=-1)
        cost += w["foot_slip"] * np.sum(footvel[..., :2]**2 * ref["stance"][None, ..., None], axis=(-1, -2))
        joint_indices = 1 + self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        cost += w["joint"] * np.mean((s[..., joint_indices] - self._joint_reference[None])**2, axis=-1)
        residual_cost = w["residual"] * np.mean(candidates[:, :horizon]**2, axis=-1)
        cost += np.repeat(residual_cost, len(self._forces), axis=0)
        if drift_tolerant:
            total = np.mean(cost, axis=1)
            if np.any(~ref["stance"]):
                # Score net progress over the preview. Individual support
                # phases may briefly move backward; sideways speed is free.
                forward = np.column_stack((np.cos(ref["yaw"]), np.sin(ref["yaw"])))
                speed = np.mean(np.sum(velocity[..., :2] * forward, axis=-1), axis=1)
                total += w["forward_progress"] * np.maximum(0., self.min_forward_speed - speed)**2
            if w["lateral_capture"] > 0.:
                # Velocity-only LIP capture position in the lateral reference axis.
                # Both predicted sole centers bound the interval, including a swing
                # foot. This measures an opportunity to catch the CoM during a step.
                lateral = np.column_stack((-np.sin(ref["yaw"]), np.cos(ref["yaw"])))
                capture_time = np.sqrt(np.maximum(com[..., 2], 0.) / -self.model.opt.gravity[2])
                capture_xy = com[..., :2] + capture_time[..., None] * velocity[..., :2]
                from_feet = np.sum((capture_xy[..., None, :] - feet[..., :2]) * lateral[:, None, :], axis=-1)
                beyond = np.maximum(from_feet.min(axis=-1), -from_feet.max(axis=-1))
                allowance = self.reference.profile.sole_half_width + .02
                excess = np.maximum(0., beyond - allowance)
                total += w["lateral_capture"] * np.max(excess**2, axis=1)
            # Use the actual pelvis termination variables at *all* control
            # endpoints, including the last. Each rollout represents one force.
            height = s[..., 3]
            upright = 1. - 2. * np.sum(s[..., 5:7]**2, axis=-1)
            cos_30 = np.sqrt(3.) / 2.
            low = np.maximum(0., (.60 - height) / (.60 - .45))
            tilted = np.maximum(0., (cos_30 - upright) / (cos_30 - .5))
            total += w["near_fall"] * np.max(low**2 + tilted**2, axis=1)
            falls = np.any((height < .45) | (upright < .5), axis=1)
            return total + 1e4 * falls
        fallen = (com[..., 2] < .45) | (2 * np.sum(quat[..., 1:3]**2, axis=-1) > .5)
        cost += 1e4 * fallen
        return np.mean(cost, axis=1)

    def act(self, observation: RobotObservation):
        started = time.perf_counter()
        if not isinstance(observation, RobotObservation):
            raise TypeError("act requires RobotObservation(time, qpos, qvel)")
        t = float(observation.time)
        qpos, qvel = np.asarray(observation.qpos), np.asarray(observation.qvel)
        if (not np.isfinite(t) or t < 0 or qpos.shape != (self.model.nq,)
                or qvel.shape != (self.model.nv,) or not np.all(np.isfinite(qpos))
                or not np.all(np.isfinite(qvel))):
            raise ValueError("Robot observation must have finite time and correctly shaped finite qpos/qvel")
        if self.point_goal is not None and self._first:
            self.point_goal.set_origin(qpos)
        # Build the state from the explicit observation, never from plant
        # force arrays, acceleration, contact forces or solver warm-start.
        mujoco.mj_resetData(self.model, self._observation_data)
        self._observation_data.time = t
        self._observation_data.qpos[:] = qpos
        self._observation_data.qvel[:] = qvel
        self._initial_state = np.zeros(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
        mujoco.mj_getState(self.model, self._observation_data, self._initial_state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        if self.goal_steering or self.wind_prediction == "six_hypotheses":
            mujoco.mj_forward(self.model, self._observation_data)
        if self.wind_prediction == "six_hypotheses":
            self._winds = sample_hypotheses(self._wind_rng, self.hypothesis_speeds)
            self._forces = torso_forces(self.model, self._observation_data, self._torso, self._winds)
        if self.force_observer is not None:
            if self._previous_observation is not None:
                if np.isclose(t - self._previous_observation.time, self.control_dt, atol=1e-9, rtol=0.):
                    self.force_observer.update(self._previous_observation, self._previous_command, observation)
                else:
                    self.force_observer.reset()
            estimate = self.force_observer.estimate
            self._forces = estimate.hypotheses(zero_center=self.wind_prediction == "zero_center_force",
                                              upper_gain=self.force_upper_gain)
        if self.goal_steering:
            # Reconstruct soles and pelvis heading solely from the observed robot state.
            rotation = self._observation_data.xmat[self.model.body("pelvis").id]
            measured_heading = float(np.arctan2(rotation[3], rotation[0]))
            feet_xy = np.stack([self._observation_data.sensordata[self.sensor_slices[name]][:2]
                                for name in ("left_foot_pos", "right_foot_pos")])
            inferred_force = self.force_observer.estimate.center_N if self.wind_prediction == "feedback_force" else (0., 0.)
            self.reference.update(t, qpos[:2], measured_heading, feet_xy,
                                  pelvis_velocity_xy=qvel[:2], inferred_force_xy=inferred_force)
        future = t + np.arange(self.dial_config.horizon_steps + 1) * self.control_dt
        preview = self.reference.batch(future)
        self._reference_controls = preview["joint_targets"]
        self._cost_reference = {key: value[:-1] for key, value in preview.items()}
        self._joint_reference = self._reference_controls[1:]
        if not self._first:
            self.nodes = self.optimizer.shift(self.nodes, tail_action=np.zeros(len(self.active)))
        count = self.dial_config.init_iterations if self._first else self.dial_config.iterations
        result = self.optimizer.optimize(self.nodes, self._rollout_cost, iterations=count,
                                         selection=self.action_selection)
        self.nodes = result.nodes.copy()
        self._first = False
        target = self._reference_controls[0].copy()
        target[self.active] += self.action_scale * result.controls[0]
        target = np.clip(target, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])
        self.last_plan_info = {"planning_s": time.perf_counter() - started,
                               "samples": self.dial_config.samples, "iterations": count,
                               "horizon_s": self.dial_config.horizon_steps * self.control_dt,
                               "diagnostics": result.diagnostics}
        if self.record_predictions:
            initial_costs, candidate_falls, _, _ = self._wind_outcomes
            index = result.diagnostics[-1]["selected_candidate_index"]
            selected = index
            if selected is None:
                # A weighted action may not equal any sampled candidate.
                self._rollout_cost(result.controls[None])
                selected = 0
            costs, falls, exits, divergent = self._wind_outcomes
            self.last_plan_info.update(
                planning_s=time.perf_counter() - started, action_selection=self.action_selection,
                candidate_count=len(initial_costs), wind_hypothesis_count=len(self._forces),
                optimization_horizon_rollouts=count * len(initial_costs) * len(self._forces),
                selected_plan_diagnostic_rollouts=len(self._forces) if index is None else 0,
                hypothesis_torso_forces_xy_N=self._forces.tolist(),
                candidate_predicted_fall_counts=candidate_falls.sum(axis=1).tolist(),
                selected_candidate_index=index, selected_costs_by_wind=costs[selected].tolist(),
                selected_predicted_falls_by_wind=falls[selected].tolist(),
                selected_predicted_exits_by_wind=exits[selected].tolist(),
                selected_divergent_by_wind=divergent[selected].tolist())
            if self.force_observer is None:
                self.last_plan_info["wind_hypotheses_xy_mps"] = self._winds.tolist()
            else:
                self.last_plan_info.update(force_observer=estimate.diagnostics(), sampling_seed=self._observer_run_seed,
                                           hypothesis_center_xy_N=(estimate.center_N.tolist()
                                               if self.wind_prediction == "feedback_force" else [0., 0.]))
                self._previous_observation = RobotObservation(t, qpos.copy(), qvel.copy())
                self._previous_command = target.copy()
        if self.point_goal is not None:
            self.last_plan_info.update(goal_xy_m=self.point_goal.goal_xy.tolist(),
                                       goal_distance_m=float(np.linalg.norm(qpos[:2] - self.point_goal.goal_xy)))
        if self.goal_steering:
            self.last_plan_info.update(goal_xy_m=self.reference.goal_xy.tolist(),
                                       goal_distance_m=float(np.linalg.norm(self.reference.goal_xy - qpos[:2])),
                                       measured_heading_rad=measured_heading,
                                       desired_heading_rad=float(preview["yaw"][0]),
                                       horizon_end_desired_heading_rad=float(preview["yaw"][-1]),
                                       planned_com_xy_m=self._cost_reference["com"][:, :2].tolist())
        return target

    def metadata(self):
        metadata = {"method": "DIAL-MPC G1 CPU port", "config": self.config,
                "plant": "full floating-base/contact MuJoCo dynamics with position-PD actuators",
                "active_actuators": self.active.tolist(), "reference": self.reference.metadata(),
                "wind_prediction": self.wind_prediction, "action_selection": self.action_selection,
                "observation": "time,qpos,qvel", "external_load_access": "none",
                "solver_warmstart": "zero; never copied from plant",
                "state_estimation": "ideal simulator pose/velocity; hardware requires an estimator",
                "future_random_disturbance_access": False, "real_time_claim": False}
        if self.wind_prediction == "six_hypotheses":
            metadata.update(hypothesis_speeds_mps=self.hypothesis_speeds.tolist(),
                            wind_hypothesis_model="Three independent uniform world azimuths with opposite pairs. "
                            "Redrawn per control update with SeedSequence(MPC seed, spawn_key=(1,)). "
                            "Equal-weight mean cost over six futures per candidate.",
                            internal_drag="Horizontal lumped torso CoM drag with 0.25 m^2, Cd=1, rho=1.225 kg/m^3. "
                            "Each force uses the observed torso velocity and is held fixed over the preview.")
        if self.force_observer is not None:
            observer = self.force_observer
            metadata.update(force_observer=dict(
                estimation="Horizontal equivalent torso force from five finite-difference one-control-step "
                           "predictions per observed interval, the previous clipped target and observed G1 velocities.",
                force_frame="world XY at torso CoM, newtons", max_intervals=observer.window,
                finite_difference_N=observer.probe_N, ridge_prior_scale_N=observer.prior_scale_N,
                center_limit_N=observer.center_limit_N, radius_limits_N=[observer.min_radius_N, observer.max_radius_N],
                velocity_residual_scales=observer.velocity_scale.tolist(),
                objective="Equal mean candidate cost over six persistent horizontal torso forces.",
                force_upper_gain=self.force_upper_gain,
                hypotheses=("Five regular hexagon forecasts plus one aligned with the fitted push; "
                            "upper magnitude = gain times estimated magnitude plus uncertainty radius."
                            if self.force_upper_gain > 1. and self.wind_prediction == "feedback_force"
                            else "Regular world-frame hexagon."),
                center="estimated" if self.wind_prediction == "feedback_force" else "zero"))
        if self.goal_steering:
            metadata.update(reference_mode="goal_steering", goal_xy_m=self.reference.goal_xy.tolist(),
                            goal_offset_xy_m=self.config["goal_offset"], goal_radius_m=self.config["goal_radius"],
                            max_turn_per_step_rad=self.config["max_turn_per_step"])
        if self.point_goal is not None:
            metadata["reference"] = {**metadata["reference"], "kind": "straight time-indexed G1 IK action proposal"}
            metadata.update(objective=self.objective, work_weight=self.point_goal.work_weight,
                            reference_mode="straight_gait_proposal", goal_xy_m=self.point_goal.goal_xy.tolist(),
                            goal_offset_xy_m=self.point_goal.offset.tolist(), goal_radius_m=self.config.get("goal_radius", .10),
                            reference_pelvis_height_m=self.point_goal.height)
        if self.objective == "drift_tolerant_walking":
            metadata.update(objective=self.objective, min_forward_speed_mps=self.min_forward_speed,
                            weights=self.weights.copy(), near_fall_height_m=.60, near_fall_tilt_deg=30.,
                            fall_penalty=1e4)
            if self.weights["lateral_capture"] > 0.:
                metadata["lateral_capture"] = dict(
                    weight_per_m2=self.weights["lateral_capture"], slack_m=.02,
                    sole_half_width_m=self.reference.profile.sole_half_width,
                    definition="Maximum squared lateral excursion of velocity-only LIP capture position "
                               "beyond both predicted sole centers plus half-width and slack, per force rollout.")
        return metadata

    def close(self):
        self.rollout.close()
        if self.force_observer is not None:
            self.force_observer.close()

"""Run the G1 walker with DIAL-MPC on the CPU.

The default trial walks toward a goal 10 metres ahead in a 25%-scale vortex.
The planner estimates horizontal force from robot motion. CPU planning runs
synchronously on each control step.
The CLI returns success when every goal trial records an upright entry and
has no integration or controller error. Other trials must complete their duration.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from sim_env.disturbances import DisturbanceConfig, DisturbanceScheduler
from sim_env.g1_model import DEFAULT_FLOOR_BOUNDS
from sim_env.g1_physics import G1PhysicsEnv
from sim_env.wind_fields import WindFieldConfig, make_wind_field
from .observation import RobotObservation


CASES = ("calm", "random", "tornado", "side_wind")
DEFAULT_GOAL_RADIUS = .10
MPC_DIR = Path(__file__).resolve().parent
DEFAULT_CONTROLLER = MPC_DIR / "configs" / "g1_steering_force.json"
DEFAULT_OUTPUT = MPC_DIR.parent / "outputs" / "dial_mpc" / "force_steering"


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _state(env):
    feet = [env.model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    contacts = np.zeros(2, dtype=bool)
    for contact in env.data.contact[:env.data.ncon]:
        bodies = (int(env.model.geom_bodyid[contact.geom1]), int(env.model.geom_bodyid[contact.geom2]))
        for i, foot in enumerate(feet):
            if foot in bodies and 0 in bodies:
                contacts[i] = True
    return {"time": float(env.data.time), "qpos": env.data.qpos.copy(),
            "qvel": env.data.qvel.copy(), "ctrl": env.data.ctrl.copy(),
            "sole_position_m": env.data.site_xpos[list(env.profile.sole_site_ids)].copy(),
            "foot_contact": contacts,
            "upright": float(env.data.xmat[env.profile.root_body_id].reshape(3, 3)[2, 2])}


def _goal_options(config, offset, radius):
    if offset is None:
        offset = config.get("goal_offset")
    if offset is not None:
        offset = np.asarray(offset, dtype=float)
        if offset.shape != (2,) or not np.all(np.isfinite(offset)):
            raise ValueError("goal_offset must contain two finite world-frame offsets in metres")
    radius = np.asarray(config.get("goal_radius", DEFAULT_GOAL_RADIUS) if radius is None else radius, dtype=float)
    if radius.ndim != 0 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("goal_radius must be a finite positive number in metres")
    return offset, float(radius)


def _goal_floor_bounds(offset, radius):
    from .reference import ReferenceConfig
    # Keep the original test patch wherever the disk fits. Beyond it, leave
    # five metres around the target as in the long-floor 10 m experiment.
    lower, upper = np.array(DEFAULT_FLOOR_BOUNDS)
    target = np.asarray(ReferenceConfig().start_xy) + offset
    padding = max(5., radius + .25)
    # Reference IK adjusts the initial pelvis slightly relative to its nominal XY.
    lower = np.where(target - radius - .1 <= lower, np.minimum(lower, np.floor(target - padding)), lower)
    upper = np.where(target + radius + .1 >= upper, np.maximum(upper, np.ceil(target + padding)), upper)
    return np.stack((lower, upper))


def _record_goal(trajectory, plans, offset, radius, floor_bounds):
    xy = trajectory["qpos"][:, :2]
    goal = xy[0] + offset
    distance = np.linalg.norm(xy - goal, axis=1)
    upright = (trajectory["qpos"][:, 2] >= .45) & (trajectory["upright"] >= .5)
    lower, upper = floor_bounds
    eligible = upright & np.all((xy >= lower) & (xy <= upper), axis=1)
    hits = np.flatnonzero(eligible & (distance <= radius))
    w, x, y, z = trajectory["qpos"][:, 3:7].T
    heading = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    displacement = xy[-1] - xy[0]
    trajectory.update(pelvis_xy_m=xy, pelvis_heading_rad=heading, goal_distance_m=distance)
    commands = [p for p in plans if p.get("desired_heading_rad") is not None]
    if commands:
        trajectory["desired_heading_time_s"] = np.array([p["time_s"] for p in commands])
        trajectory["desired_heading_rad"] = np.array([p["desired_heading_rad"] for p in commands])
    direction = offset / distance[0] if distance[0] > 0. else None
    return {
        "goal_offset_xy_m": offset, "goal_xy_m": goal, "goal_radius_m": radius,
        "floor_bounds_xy_m": floor_bounds, "initial_xy_m": xy[0], "terminal_xy_m": xy[-1],
        "goal_success": bool(hits.size),
        "goal_success_definition": "first sampled pelvis entry into the goal disk while upright and inside the arena; recording continues",
        "first_upright_goal_entry_s": trajectory["time"][hits[0]] if hits.size else None,
        "terminal_goal_distance_m": distance[-1], "minimum_goal_distance_m": np.min(distance),
        "minimum_upright_goal_distance_m": np.min(distance[eligible]) if np.any(eligible) else None,
        "goal_progress_m": distance[0] - distance[-1],
        "along_goal_direction_m": float(displacement @ direction) if direction is not None else None,
        "cross_track_displacement_m": float(displacement @ [-direction[1], direction[0]]) if direction is not None else None,
        "lateral_displacement_world_y_m": displacement[1],
        "initial_pelvis_heading_rad": heading[0], "terminal_pelvis_heading_rad": heading[-1],
        "terminal_travel_bearing_rad": np.arctan2(displacement[1], displacement[0]) if np.linalg.norm(displacement) > 1e-9 else None,
    }


def run_episode(env, controller, *, duration, output, scenario, seed,
                controller_config=None, disturbance_metadata=None, wind_metadata=None,
                goal_offset=None, goal_radius=None):
    """Integrate an already initialized physical environment; never reset it."""
    output = Path(output)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")
    config = controller_config if controller_config is not None else getattr(controller, "config", {})
    offset, radius = _goal_options(config, goal_offset, goal_radius)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(env.model, str(output / "model.mjb"), None)
    records = [_state(env)]
    plans, timings = [], []
    failure = None
    began = time.perf_counter()
    count = int(np.ceil(duration / env.control_dt - 1e-9))
    progress_at = time.perf_counter()
    for step in range(count):
        plan_start = time.perf_counter()
        try:
            targets = np.asarray(controller.act(RobotObservation.from_data(env.data)), dtype=float)
            if targets.shape != (env.model.nu,) or not np.all(np.isfinite(targets)):
                raise ValueError("Controller returned invalid joint-position targets")
            # G1PhysicsEnv clips to hardware position bounds. The planner must
            # model those same bounds; record clipping instead of concealing it.
            clipped = np.clip(targets, env.model.actuator_ctrlrange[:, 0], env.model.actuator_ctrlrange[:, 1])
            elapsed_plan = time.perf_counter() - plan_start
            plans.append({"time_s": float(env.data.time),
                          **getattr(controller, "last_plan_info", {}),
                          "wall_seconds": elapsed_plan,
                          "target_clipped_fraction": float(np.mean(targets != clipped))})
            timings.append(elapsed_plan)
            env.step_joint_targets(targets)
            if env.data.time <= records[-1]["time"]:
                raise RuntimeError("physical time did not advance")
            records.append(_state(env))
            failure = env.failure_reason()
        except (RuntimeError, ValueError, FloatingPointError) as error:
            failure = f"integration_or_controller_error: {error}"
        if failure:
            break
        if (step + 1) % 25 == 0 or time.perf_counter() - progress_at >= 15:
            print(f"{scenario}: {env.data.time:.2f}/{duration:.2f} simulated seconds, "
                  f"x={env.data.qpos[0]:.3f} m, z={env.data.qpos[2]:.3f} m, "
                  f"last plan {elapsed_plan:.3f} s", flush=True)
            progress_at = time.perf_counter()
    wall_seconds = time.perf_counter() - began
    trajectory = {key: np.asarray([record[key] for record in records]) for key in records[0]}
    trajectory["planner_seconds"] = np.asarray(timings)
    sample_shapes = ((), (3,), (3,), (3,), (env.model.nbody, 3), (env.model.nbody, 3), (env.model.nbody, 3))
    sample_keys = ("wind_sample_time_s", "wind_force_N", "wind_torque_about_com_Nm", "wind_com_m",
                   "wind_body_forces_N", "wind_body_torques_Nm", "wind_body_com_m")
    for i, (key, shape) in enumerate(zip(sample_keys, sample_shapes)):
        trajectory[key] = np.asarray([sample[i] for sample in env.wind_history]).reshape((-1, *shape))
    disturbance_shapes = ((), (env.model.nbody, 3), (env.model.nbody, 3), (env.model.nv,))
    disturbance_keys = ("disturbance_sample_time_s", "disturbance_body_forces_N",
                        "disturbance_body_torques_Nm", "disturbance_joint_torques_Nm")
    for i, (key, shape) in enumerate(zip(disturbance_keys, disturbance_shapes)):
        trajectory[key] = np.asarray([sample[i] for sample in env.disturbance_history]).reshape((-1, *shape))
    goal_metrics = {} if offset is None else _record_goal(trajectory, plans, offset, radius, env.floor_bounds)
    np.savez_compressed(output / "trajectory.npz", **trajectory)
    speed = float(getattr(controller, "command_speed", (controller_config or {}).get("speed", .2)))
    duration_actual = float(trajectory["time"][-1])
    progress = float(trajectory["qpos"][-1, 0] - trajectory["qpos"][0, 0])
    velocities = trajectory["qvel"][1:, :2]
    tracking_rmse = float(np.sqrt(np.mean(np.sum((velocities - [speed, 0])**2, axis=1)))) if len(velocities) else None
    contacts = trajectory["foot_contact"]
    liftoffs = np.sum(contacts[:-1] & ~contacts[1:], axis=0) if len(contacts) > 1 else np.zeros(2, dtype=int)
    landings = np.sum(~contacts[:-1] & contacts[1:], axis=0) if len(contacts) > 1 else np.zeros(2, dtype=int)
    completed = bool(failure is None and duration_actual >= duration - 1e-8)
    walking = bool(completed and progress >= .6 * speed * duration and np.all(landings >= 1)
                   and tracking_rmse is not None and tracking_rmse < .25)
    summary = {"controller": getattr(controller, "name", "DIAL-MPC G1 CPU port"), "scenario": scenario, "seed": int(seed),
               "model": "Unitree G1 29-DoF; full floating-base/contact MuJoCo dynamics",
               "actuation": "29 force-limited joint-position actuators; targets optimized by the controller",
               "execution": "synchronous offline CPU planning; no real-time claim",
               "requested_duration_s": float(duration), "elapsed_simulation_s": duration_actual,
               "completed_requested_duration": completed, "failure_reason": failure,
               "walking_success": walking,
               "walking_success_definition": "finish without failure; >=60% commanded forward travel; both feet land at least once; planar velocity RMSE<0.25m/s",
               "command_speed_mps": speed, "forward_progress_m": progress,
               "velocity_tracking_rmse_mps": tracking_rmse,
               "left_right_liftoffs": liftoffs.tolist(), "left_right_landings": landings.tolist(),
               "left_right_max_sole_height_m": np.max(trajectory["sole_position_m"][:, :, 2], axis=0).tolist(),
               "minimum_pelvis_height_m": float(np.min(trajectory["qpos"][:, 2])),
               "minimum_upright_cosine": float(np.min(trajectory["upright"])),
               "wall_seconds": wall_seconds,
               "planner_mean_seconds": float(np.mean(timings)) if timings else None,
               "planner_p95_seconds": float(np.percentile(timings, 95)) if timings else None,
               "control_dt_s": env.control_dt, "physics_dt_s": env.physics_dt,
               "controller_config": controller_config or {},
               "controller_metadata": controller.metadata() if hasattr(controller, "metadata") else {},
               "drag_model": env.drag_model, "wind_scale": env.wind_scale,
               "wind_config": asdict(env.wind_config), "wind_field": wind_metadata,
               "disturbances": disturbance_metadata, "max_drag_force_N": env.max_wind_force,
               "max_drag_torque_about_com_Nm": env.max_wind_torque_com,
               "surface_model": env.surface_drag.metadata() if env.surface_drag else None,
               "initial_qpos": trajectory["qpos"][0], "final_qpos": trajectory["qpos"][-1],
               "mujoco_warning_counts": env.data.warning.number.tolist(),
               "state_convention": "actual integrated states, including initial and last valid physical state",
               "load_convention": "loads at START of every 0.002s physics step; separate timestamps"}
    summary.update(goal_metrics)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False, default=json_value), encoding="utf-8")
    (output / "planner.json").write_text(json.dumps(plans, indent=2, allow_nan=False, default=json_value), encoding="utf-8")
    return summary


def run_case(args, scenario):
    from .controller import DIALController
    config = json.loads(Path(args.controller_config).read_text(encoding="utf-8")) if args.controller_config else {}
    config["duration"] = max(float(config.get("duration", 0.)), args.duration)
    offset, radius = _goal_options(config, getattr(args, "goal_offset", None), getattr(args, "goal_radius", None))
    floor_bounds = None
    if offset is not None:
        config.update(goal_offset=offset.tolist(), goal_radius=radius)
        floor_bounds = _goal_floor_bounds(offset, radius)
    native_calm = scenario == "calm"
    if scenario == "side_wind":
        speed = getattr(args, "side_wind_mps", None)
        if speed is None or not np.isfinite(speed) or speed < 0:
            raise ValueError("side_wind requires a finite nonnegative --side-wind-mps")
        wind_cfg = WindFieldConfig(kind="uniform", velocity_mps=(0., speed, 0.))
    else:
        wind_cfg = WindFieldConfig(kind="tornado" if scenario == "tornado" else "calm")
    field = None if native_calm else make_wind_field(wind_cfg)
    env = G1PhysicsEnv(wind_scale=0. if native_calm else args.wind_scale if scenario == "tornado" else 1.,
                       drag_model="none" if native_calm else "surface", wind_field=field, record_wind_history=True,
                       surface_max_patches=args.surface_patches, floor_bounds=floor_bounds)
    controller = DIALController(env, config)
    try:
        env.reset(qpos=controller.initial_qpos, base_xy=controller.initial_qpos[:2])
        controller.reset(seed=args.seed)
        scheduler = DisturbanceScheduler(env.model, DisturbanceConfig(
            enabled=scenario == "random", settle_time_s=.25,
            interval_s=(.35, .65), duration_s=(.12, .25)))
        scheduler.reset(seed=args.seed + 100000, horizon_s=args.duration, strength=args.disturbance_strength)
        env.disturbance_callback = None if native_calm else scheduler.sample
        output = Path(args.output) / scenario
        summary = run_episode(env, controller, duration=args.duration, output=output,
                              scenario=scenario, seed=args.seed, controller_config=config,
                              disturbance_metadata=scheduler.metadata(),
                              wind_metadata=None if field is None else field.metadata())
    finally:
        controller.close()
    outcome_keys = ("walking_success",) if offset is None else ("goal_success", "first_upright_goal_entry_s", "terminal_goal_distance_m")
    print(json.dumps({key: summary[key] for key in ("scenario", "elapsed_simulation_s", "forward_progress_m",
                      *outcome_keys, "failure_reason", "wall_seconds")}, indent=2, default=json_value), flush=True)
    if args.video:
        from .render import render_run
        render_run(output)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["tornado"],
                        help="physical conditions to run (default tornado). Calm disables aerodynamic and injected loads")
    parser.add_argument("--duration", type=float, default=65., help="simulated seconds (default %(default)s)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--goal-offset", type=float, nargs=2, metavar=("DX", "DY"),
                        help="point goal in world metres relative to the initial pelvis position")
    parser.add_argument("--goal-radius", type=float, help="goal tolerance in metres (default 0.10; overrides config)")
    parser.add_argument("--controller-config", type=Path, default=DEFAULT_CONTROLLER,
                        help="DIALController configuration JSON (default g1_steering_force.json)")
    parser.add_argument("--wind-scale", type=float, default=.25, help="tornado wind speed multiplier (default %(default)s)")
    parser.add_argument("--side-wind-mps", type=float, help="steady uniform wind speed along world +Y, for --cases side_wind")
    parser.add_argument("--disturbance-strength", type=float, default=.2, help="fraction of 150N/20Nm/30Nm event peaks")
    parser.add_argument("--surface-patches", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="run directory (default: %(default)s); each case directory must be empty")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(argv)
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("duration must be finite and positive")
    if "side_wind" in args.cases and (args.side_wind_mps is None or not np.isfinite(args.side_wind_mps)
                                      or args.side_wind_mps < 0):
        parser.error("--cases side_wind requires a finite nonnegative --side-wind-mps")
    try:
        _goal_options({}, args.goal_offset, args.goal_radius)
    except ValueError as error:
        parser.error(str(error))
    summaries = [run_case(args, scenario) for scenario in args.cases]
    for row in summaries:
        if "first_upright_goal_entry_s" in row:
            error = (row["failure_reason"] or "").startswith("integration_or_controller_error:")
            if row["first_upright_goal_entry_s"] is None or error:
                return 1
        elif not row["completed_requested_duration"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

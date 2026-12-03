"""Evaluate the G1's per-frame capture-point margin and per-episode statistics.

Run with `python -m experiments.dial_mpc.stability` from the repository root.
Supply recorded case directories via --runs to skip the controller simulation.
"""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from sim_env.gait import _convex_hull
from sim_env.g1_model import get_floor_bounds
from .common import OUTPUT_ROOT, add_trial_arguments, output_dir, run_trial, trial_settings


STANDARD_GOAL_OFFSET_XY_M = (0.50, 0.)
STANDARD_GOAL_RADIUS_M = 0.10


def signed_margin(points, xcom):
    """Distance in metres to the loaded support hull, positive inside and negative outside."""
    # Coordinate rounding matches the shared PPO margin implementation.
    unique = np.unique(np.round(points, 6), axis=0)
    if len(unique) == 0:
        return np.nan, 0
    if len(unique) == 1:
        return -float(np.linalg.norm(xcom - unique[0])), 1
    hull = _convex_hull(unique) if len(unique) > 2 else unique
    edges = np.roll(hull, -1, axis=0) - hull
    offsets = xcom - hull
    along = np.clip(np.sum(offsets * edges, axis=1) / np.sum(edges**2, axis=1), 0, 1)
    distance = float(np.min(np.linalg.norm(offsets - along[:, None] * edges, axis=1)))
    inside = len(hull) >= 3 and np.all(edges[:, 0] * offsets[:, 1] >= edges[:, 1] * offsets[:, 0])
    return distance if inside else -distance, len(hull)


def measure(model, data, root, floor, feet):
    """Measure whole-robot CoM relative to foot–floor contacts carrying over 1 N."""
    points = []
    wrench = np.empty(6)
    for i, contact in enumerate(data.contact[:data.ncon]):
        if floor not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == floor else contact.geom1
        if model.geom_bodyid[other] not in feet:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        if wrench[0] > 1.0:
            points.append(contact.pos[:2].copy())
    mujoco.mj_subtreeVel(model, data)
    com = data.subtree_com[root]
    velocity = data.subtree_linvel[root]
    # The saved test floor is flat at z=0.
    omega = np.sqrt(-model.opt.gravity[2] / com[2])
    xcom = com[:2] + velocity[:2] / omega
    margin, hull_size = signed_margin(np.asarray(points).reshape(-1, 2), xcom)
    return {"com_x_m": com[0], "com_y_m": com[1], "com_z_m": com[2],
            "com_vx_mps": velocity[0], "com_vy_mps": velocity[1],
            "xcom_x_m": xcom[0], "xcom_y_m": xcom[1], "loaded_contacts": len(points),
            "hull_vertices": hull_size, "signed_margin_m": margin}


def replay(label, folder, *, goal_offset_xy=STANDARD_GOAL_OFFSET_XY_M,
           goal_radius=STANDARD_GOAL_RADIUS_M):
    """Integrate saved controls and per-physics-step loads; verify against archived states."""
    folder = Path(folder)
    if goal_offset_xy is not None:
        goal_offset_xy = np.asarray(goal_offset_xy, dtype=float)
        if goal_offset_xy.shape != (2,) or not np.all(np.isfinite(goal_offset_xy)):
            raise ValueError("goal_offset_xy must be a finite pair of world-frame offsets in meters")
        if goal_radius is None or not np.isfinite(goal_radius) or goal_radius <= 0:
            raise ValueError("goal_radius must be positive and finite")
    model = mujoco.MjModel.from_binary_path(str(folder / "model.mjb"))
    data = mujoco.MjData(model)
    keys = ("time", "qpos", "qvel", "ctrl", "wind_sample_time_s", "disturbance_sample_time_s",
            "wind_body_forces_N", "disturbance_body_forces_N", "wind_body_torques_Nm",
            "disturbance_body_torques_Nm", "disturbance_joint_torques_Nm")
    with np.load(folder / "trajectory.npz") as archive:
        log = {key: archive[key] for key in keys}
    times = log["time"]
    dt = model.opt.timestep
    if times.ndim != 1 or len(times) == 0:
        raise ValueError(f"{label}: trajectory must contain an initial frame")
    if any(not np.all(np.isfinite(log[key])) for key in ("time", "qpos", "qvel", "ctrl")):
        raise ValueError(f"{label}: recorded time, states and controls must be finite")
    substeps = round((times[1] - times[0]) / dt) if len(times) > 1 else 0
    if len(times) > 1 and substeps < 1:
        raise ValueError(f"{label}: trajectory time must advance")
    load_times = times[0] + dt * np.arange((len(times) - 1) * substeps)
    for name in ("wind_sample_time_s", "disturbance_sample_time_s"):
        np.testing.assert_allclose(log[name], load_times, atol=1e-10, rtol=0)
    force = log["wind_body_forces_N"] + log["disturbance_body_forces_N"]
    torque = log["wind_body_torques_Nm"] + log["disturbance_body_torques_Nm"]
    joint_torque = log["disturbance_joint_torques_Nm"]
    root, floor = model.body("pelvis").id, model.geom("test_floor").id
    lower, upper = get_floor_bounds(model)
    feet = {model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")}
    mujoco.mj_resetData(model, data)
    data.time = times[0]
    data.qpos[:] = log["qpos"][0]
    data.qvel[:] = log["qvel"][0]
    data.ctrl[:] = log["ctrl"][0]
    rows = []
    pos_error = vel_error = 0.
    work_j = 0.
    goal_xy = None if goal_offset_xy is None else data.qpos[:2] + goal_offset_xy
    first_goal_time = None
    for frame, time in enumerate(times):
        if frame:
            # ctrl[frame] is the action held over the preceding control interval.
            data.ctrl[:] = log["ctrl"][frame]
            for step in range((frame - 1) * substeps, frame * substeps):
                # Match G1PhysicsEnv's pre-load forward pass and held joint targets.
                mujoco.mj_forward(model, data)
                data.xfrc_applied[:, :3] = force[step]
                data.xfrc_applied[:, 3:] = torque[step]
                data.qfrc_applied[:] = joint_torque[step]
                mujoco.mj_step(model, data)
                # MuJoCo's actuation fields still describe the integration
                # interval's start. All 29 actuators are single-joint hinges.
                work_j += dt * float(np.sum(np.abs(data.actuator_force * data.actuator_velocity)))
        # Native end-of-interval load convention, including at the terminal frame.
        mujoco.mj_forward(model, data)
        np.testing.assert_allclose(data.time, time, rtol=0, atol=1e-10)
        pos_error = np.maximum(pos_error, np.max(np.abs(data.qpos - log["qpos"][frame])))
        vel_error = np.maximum(vel_error, np.max(np.abs(data.qvel - log["qvel"][frame])))
        goal_error = None if goal_xy is None else float(np.linalg.norm(data.qpos[:2] - goal_xy))
        upright = data.xpos[root, 2] >= 0.45 and data.xmat[root, 8] >= 0.5
        in_arena = np.all((data.qpos[:2] >= lower) & (data.qpos[:2] <= upper))
        if first_goal_time is None and upright and in_arena and goal_error is not None and goal_error <= goal_radius:
            first_goal_time = time
        rows.append({"case": label, "frame": frame, "time_s": time,
                     "goal_distance_m": goal_error, "absolute_actuator_work_j": work_j,
                     **measure(model, data, root, floor, feet)})
    if not (pos_error <= 1e-8 and vel_error <= 1e-8):
        raise ValueError(f"{label}: replay differs from recorded states: {pos_error=}, {vel_error=}")
    margins = np.array([row["signed_margin_m"] for row in rows])
    valid = margins[np.isfinite(margins)]
    sizes = np.array([row["hull_vertices"] for row in rows])
    summary = {
        "case": label, "source_run": folder.as_posix(), "elapsed_s": times[-1] - times[0],
        "total_frames": len(rows), "valid_frames": len(valid),
        "empty_frames": sum(sizes == 0), "point_frames": sum(sizes == 1),
        "segment_frames": sum(sizes == 2), "polygon_frames": sum(sizes >= 3),
        "mean_margin_m": np.mean(valid) if valid.size else np.nan,
        "max_margin_m": np.max(valid) if valid.size else np.nan,
        "p95_margin_m": np.percentile(valid, 95) if valid.size else np.nan,
        "p05_margin_m": np.percentile(valid, 5) if valid.size else np.nan,
        "absolute_actuator_work_j": work_j, "goal_first_upright_entry_s": first_goal_time,
        "standard_goal_offset_x_m": goal_offset_xy[0] if goal_xy is not None else None,
        "standard_goal_offset_y_m": goal_offset_xy[1] if goal_xy is not None else None,
        "standard_goal_radius_m": goal_radius if goal_xy is not None else None,
        "max_absolute_qpos_replay_error": pos_error, "max_absolute_qvel_replay_error": vel_error,
    }
    return rows, summary


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None, *, legacy=False):
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--runs", "--recordings", type=Path, nargs="+", metavar="DIR",
                         help="analyze recorded case directories using their recorded goals")
    sources.add_argument("--comparison", type=Path,
                         help="legacy case manifest scored against a standard goal (default offset 0.5, 0 m)")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "stability")
    parser.add_argument("--wind-scales", "--scales", type=float, nargs="+", default=[0., .25, 1.],
                        help="fresh trials: 0 disables aerodynamics, positive values scale vortex wind speed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7], help="controller seeds for fresh trials")
    add_trial_arguments(parser)
    fresh_goal_offset = parser.get_default("goal_offset")
    parser.set_defaults(goal_offset=None)
    if legacy:
        parser.set_defaults(output=Path("outputs/dial_mpc/capture_margins"))
    args = parser.parse_args(argv)
    if legacy and not args.runs and not args.comparison:
        args.comparison = Path("outputs/dial_mpc/unknown_disturbances/comparison_2x2_results.json")
    if args.goal_offset is None:
        args.goal_offset = STANDARD_GOAL_OFFSET_XY_M if args.comparison else fresh_goal_offset
    destination = output_dir(args.output)
    destination.mkdir(parents=True, exist_ok=True)

    if args.comparison:
        manifest = json.loads(args.comparison.read_text(encoding="utf-8"))
        cases = [(entry["label"], Path(entry["source_run"])) for entry in manifest["cases"]]
    elif args.runs:
        cases = [(path.as_posix(), path) for path in args.runs]
    else:
        if any(not np.isfinite(scale) or scale < 0. for scale in args.wind_scales):
            parser.error("wind scales must be finite and nonnegative")
        if any(seed < 0 for seed in args.seeds):
            parser.error("seeds must be nonnegative")
        cases = []
        settings = trial_settings(args)
        for scale in dict.fromkeys(args.wind_scales):
            scenario = "tornado" if scale else "calm"
            for seed in dict.fromkeys(args.seeds):
                label = f"{scenario}_scale_{scale}_seed_{seed}"
                folder, _ = run_trial(scenario, scale, seed, settings, destination / "runs" / label)
                cases.append((label, folder))
    if not cases:
        parser.error("no recordings to evaluate")
    if len(set(label for label, _ in cases)) != len(cases):
        parser.error("case labels must be unique")

    summaries = []
    with TemporaryDirectory(dir=destination) as scratch:
        scratch = Path(scratch)
        with (scratch / "frames.csv").open("w", newline="", encoding="utf-8") as output:
            writer = None
            for label, folder in cases:
                metadata = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
                offset = args.goal_offset if args.comparison else metadata.get("goal_offset_xy_m")
                radius = args.goal_radius if args.comparison else metadata.get("goal_radius_m")
                rows, summary = replay(label, folder, goal_offset_xy=offset, goal_radius=radius)
                summary.update({key: metadata.get(key) for key in (
                    "scenario", "seed", "wind_scale", "drag_model", "requested_duration_s",
                    "goal_success", "completed_requested_duration", "failure_reason")})
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                summaries.append(summary)
                print(f"{label}: {summary['valid_frames']}/{summary['total_frames']} valid frames; "
                      f"mean {summary['mean_margin_m']:.4f}, max {summary['max_margin_m']:.4f}, "
                      f"p95 {summary['p95_margin_m']:.4f} m")
        write_csv(scratch / "episodes.csv", summaries)
        for name in ("frames.csv", "episodes.csv"):
            (scratch / name).replace(destination / name)
    print(f"Saved stability metrics to {destination}")


if __name__ == "__main__":
    main()

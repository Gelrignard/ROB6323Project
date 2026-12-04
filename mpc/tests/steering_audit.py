"""Compare recorded steering trials and test motion predictions conditional on executed controls."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import mujoco.rollout
import numpy as np

from mpc.force_observer import ForceObserver
from mpc.wind_hypotheses import wind_rollout_inputs

from mpc.trials import OUTPUT_ROOT, output_dir
from .force_audit import replay_estimates
from experiments.dial_mpc.max_wind import effective_controller
from experiments.dial_mpc.stability import replay, write_csv


def tilt_deg(qpos):
    upright = 1.0 - 2.0 * np.sum(qpos[..., 4:6] ** 2, axis=-1)
    return np.degrees(np.arccos(np.clip(upright, -1.0, 1.0)))


def predict_motion(model, times, qpos, qvel, targets, centers, dt, physics_dt):
    """From each sampled measured state, hold one hypothesis and replay identical actions in both models."""
    stride = round(0.10 / dt)
    horizons = [round(seconds / dt) for seconds in (0.02, 0.40)]
    substeps = round(dt / physics_dt)
    np.testing.assert_allclose(np.array([stride, *horizons]) * dt, [0.10, 0.02, 0.40], atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(substeps * physics_dt, dt, atol=1e-12, rtol=0.0)
    torso = model.body("torso_link").id
    data = mujoco.MjData(model)
    spec = int(mujoco.mjtState.mjSTATE_CTRL) | int(mujoco.mjtState.mjSTATE_XFRC_APPLIED)
    predictions = []
    with mujoco.rollout.Rollout(nthread=0) as engine:
        for start in range(0, len(times) - 1, stride):
            intervals = min(horizons[-1], len(times) - 1 - start)
            # ctrl[i] was held on (t[i-1], t[i]]. All commands are identical across the two predictors.
            actions = np.repeat(targets[start + 1 : start + 1 + intervals], substeps, axis=0)[None]
            controls = wind_rollout_inputs(actions, model, torso, np.array([[0.0, 0.0], centers[start]]))
            initial = np.r_[times[start], qpos[start], qvel[start]][None]
            states, _ = engine.rollout(
                model, data, initial, controls, control_spec=spec, initial_warmstart=np.zeros((1, model.nv))
            )
            for horizon in horizons:
                if horizon > intervals:
                    continue
                end = start + horizon
                predicted = states[:, horizon * substeps - 1]
                np.testing.assert_allclose(predicted[:, 0], times[end], atol=1e-9, rtol=0.0)
                vy = predicted[:, 1 + model.nq + 1]
                tilt = tilt_deg(predicted[:, 1 : 1 + model.nq])
                predictions.append(
                    {
                        "start_frame": start,
                        "start_s": times[start],
                        "target_s": times[end],
                        "horizon_s": horizon * dt,
                        "inferred_fx_N": centers[start, 0],
                        "inferred_fy_N": centers[start, 1],
                        "actual_vy_mps": qvel[end, 1],
                        "zero_vy_mps": vy[0],
                        "inferred_vy_mps": vy[1],
                        "actual_tilt_deg": tilt_deg(qpos[end]),
                        "zero_tilt_deg": tilt[0],
                        "inferred_tilt_deg": tilt[1],
                    }
                )
    return predictions


def forecast_errors(rows):
    scores = {}
    for horizon in sorted({row["horizon_s"] for row in rows}):
        batch = [r for r in rows if r["horizon_s"] == horizon]
        score = {"starts": len(batch)}
        for field in ("vy_mps", "tilt_deg"):
            for mode in ("zero", "inferred"):
                error = np.array([r[f"{mode}_{field}"] - r[f"actual_{field}"] for r in batch])
                score[f"{mode}_{field}_rmse"] = float(np.sqrt(np.mean(error**2)))
                score[f"{mode}_{field}_mae"] = float(np.mean(np.abs(error)))
        scores[f"{horizon:g}s"] = score
    return scores


def load_case(folder, expected_mode):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    meta = summary["controller_metadata"]
    if (
        meta["reference_mode"] != "goal_steering"
        or meta["wind_prediction"] != expected_mode
        or meta.get("external_load_access") != "none"
        or meta.get("action_selection", "weighted_mean") != "weighted_mean"
        or summary["disturbances"]["config"]["enabled"]
        or summary["disturbances"]["events"]
        or summary["scenario"] not in ("calm", "tornado")
        or any(summary["mujoco_warning_counts"])
    ):
        raise ValueError(f"Unexpected steering trial or planner at {folder}")
    config = effective_controller(meta["config"])
    del config["wind_prediction"]
    config.setdefault("action_selection", "weighted_mean")
    config.setdefault("objective", "gait_tracking")
    condition = {
        k: summary[k]
        for k in (
            "seed",
            "scenario",
            "requested_duration_s",
            "goal_xy_m",
            "goal_radius_m",
            "goal_offset_xy_m",
            "floor_bounds_xy_m",
            "wind_scale",
            "wind_field",
            "wind_config",
            "surface_model",
            "drag_model",
            "control_dt_s",
            "physics_dt_s",
        )
    }
    condition["reference"] = {
        k: meta["reference"][k]
        for k in (
            "kind",
            "goal_xy_m",
            "goal_radius_m",
            "com_height_m",
            "swing_height_m",
            "speed_mps",
            "step_duration_s",
            "max_turn_per_step_rad",
            "sample_dt_s",
        )
    }
    condition["observation"] = {
        k: meta[k]
        for k in (
            "observation",
            "external_load_access",
            "solver_warmstart",
            "future_random_disturbance_access",
        )
    }
    condition["independent_disturbances_enabled"] = summary["disturbances"]["config"]["enabled"]
    condition.update(
        controller=config, model_sha256=hashlib.sha256((folder / "model.mjb").read_bytes()).hexdigest()
    )
    with np.load(folder / "trajectory.npz") as t:
        times, qpos, qvel, targets = [t[k] for k in ("time", "qpos", "qvel", "ctrl")]
        if len(times) < 2:
            raise ValueError(f"Need at least one executed control interval in {folder}")
        for k in ("disturbance_joint_torques_Nm", "disturbance_body_forces_N", "disturbance_body_torques_Nm"):
            if np.any(t[k]):
                raise ValueError(f"Unexpected injected disturbance in {folder}")
        for k in ("time", "qpos", "qvel", "ctrl", "wind_body_forces_N", "wind_body_torques_Nm"):
            condition[f"initial_{k}"] = t[k][0].tolist()
    np.testing.assert_allclose(
        times, times[0] + np.arange(len(times)) * summary["control_dt_s"], rtol=0, atol=1e-9
    )
    return condition, (times, qpos, qvel, targets), summary


def margin_stats(frames):
    margins = np.array([f["signed_margin_m"] for f in frames])
    valid = margins[np.isfinite(margins)]
    return {
        "valid_frames": len(valid),
        "empty_frames": len(frames) - len(valid),
        "mean_margin_m": float(np.mean(valid)) if len(valid) else None,
        "max_margin_m": float(np.max(valid)) if len(valid) else None,
        "p95_margin_m": float(np.percentile(valid, 95)) if len(valid) else None,
    }


def analyze_case(folder, label, trace, summary):
    times, qpos, qvel, targets = trace
    dt, physics_dt = summary["control_dt_s"], summary["physics_dt_s"]
    model = mujoco.MjModel.from_binary_path(str(folder / "model.mjb"))
    np.testing.assert_allclose(model.opt.timestep, physics_dt, atol=1e-12, rtol=0.0)
    observer = ForceObserver(model, control_dt=dt)
    try:
        centers, radii = replay_estimates(observer, times, qpos, qvel, targets)
    finally:
        observer.close()
    online_error = None
    if label == "feedback":
        plans = json.loads((folder / "planner.json").read_text(encoding="utf-8"))
        np.testing.assert_allclose([p["time_s"] for p in plans], times[:-1], atol=1e-9, rtol=0.0)
        online = np.array(
            [[*p["force_observer"]["center_xy_N"], p["force_observer"]["radius_N"]] for p in plans]
        )
        replayed = np.column_stack((centers[:-1], radii[:-1]))
        np.testing.assert_allclose(replayed, online, atol=1e-7, rtol=0.0)
        online_error = float(np.max(np.abs(replayed - online)))
        forces = np.array([p["hypothesis_torso_forces_xy_N"] for p in plans])
        if forces.shape != (len(plans), 6, 2):
            raise ValueError(f"Expected six torso-force hypotheses at each control step in {folder}")
        np.testing.assert_allclose(np.mean(forces, axis=1), centers[:-1], rtol=0.0, atol=1e-7)
        np.testing.assert_allclose(
            np.linalg.norm(forces - centers[:-1, None, :], axis=2),
            np.broadcast_to(radii[:-1, None], forces.shape[:2]),
            rtol=0.0,
            atol=1e-7,
        )
    predictions = predict_motion(model, times, qpos, qvel, targets, centers, dt, physics_dt)
    for row in predictions:
        row["case"] = label
    frames, support = replay(
        label, folder, goal_offset_xy=summary["goal_offset_xy_m"], goal_radius=summary["goal_radius_m"]
    )
    if support["goal_first_upright_entry_s"] != summary["first_upright_goal_entry_s"]:
        raise ValueError(f"Replayed goal entry differs at {folder}")
    result = {
        k: summary[k]
        for k in (
            "first_upright_goal_entry_s",
            "elapsed_simulation_s",
            "failure_reason",
            "terminal_goal_distance_m",
            "goal_progress_m",
            "lateral_displacement_world_y_m",
        )
    }
    result.update(margin_stats(frames))
    result.update(
        {
            k: support[k]
            for k in (
                "total_frames",
                "absolute_actuator_work_j",
                "max_absolute_qpos_replay_error",
                "max_absolute_qvel_replay_error",
            )
        }
    )
    result.update(
        recording=str(folder),
        max_abs_lateral_displacement_m=float(np.max(np.abs(qpos[:, 1] - qpos[0, 1]))),
        disabled_disturbance_strength_setting=summary["disturbances"]["strength"],
        max_abs_online_observer_error_N=online_error,
        forecast_errors=forecast_errors(predictions),
    )
    return result, predictions, frames, support


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy", "--baseline", dest="legacy", type=Path, required=True,
        help="Recorded legacy goal-steering MPC case with zero predicted wind",
    )
    parser.add_argument(
        "--feedback", type=Path, help="Matching recorded feedback_force case for paired comparison"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination under outputs (default under force_steering/audit by scale and seed)",
    )
    args = parser.parse_args(argv)
    cases = [("baseline", args.legacy, *load_case(args.legacy, "none"))]
    if args.feedback:
        cases.append(("feedback", args.feedback, *load_case(args.feedback, "feedback_force")))
        if cases[0][2] != cases[1][2]:
            differing = [k for k in cases[0][2] if cases[0][2][k] != cases[1][2].get(k)]
            raise ValueError(f"Cases differ in recorded conditions: {', '.join(differing)}")
    condition = cases[0][2]
    default = (
        OUTPUT_ROOT
        / "force_steering"
        / "audit"
        / f"scale_{condition['wind_scale']:g}"
        / f"seed_{condition['seed']}"
    )
    destination = output_dir(args.output or default)
    destination.mkdir(parents=True, exist_ok=True)
    length = min(len(trace[0]) for _, _, _, trace, _ in cases)
    shared_times = cases[0][3][0][:length]
    paths = [{"time_s": t} for t in shared_times]
    report = {
        "conditions": condition,
        "cases": {},
        "matched_elapsed_s": float(shared_times[-1] - shared_times[0]),
        "prediction_protocol": "Every 0.10 s reset to recorded time, qpos and qvel. Both forecasts replay "
        "the same subsequently executed joint targets. Each holds either zero load or the observer's "
        "current equivalent horizontal force at the torso. Observer updates use only prior motion and executed "
        "commands. Outputs are world pelvis y velocity and tilt from vertical at 0.02 and 0.40 s.",
    }
    predictions, stability_frames, episodes = [], [], []
    for label, folder, _, trace, summary in cases:
        times, qpos, _, _ = trace
        np.testing.assert_allclose(times[:length], shared_times, atol=1e-9, rtol=0.0)
        displacement = qpos[:length, :2] - qpos[0, :2]
        goal_distance = np.linalg.norm(qpos[:length, :2] - summary["goal_xy_m"], axis=1)
        for i, row in enumerate(paths):
            row.update(
                {
                    f"{label}_dx_m": displacement[i, 0],
                    f"{label}_dy_m": displacement[i, 1],
                    f"{label}_goal_distance_m": goal_distance[i],
                }
            )
        result, forecast, frames, support = analyze_case(folder, label, trace, summary)
        result.update(
            controller_label="Legacy goal-steering MPC" if label == "baseline" else "Force-observer goal-steering MPC",
            matched_goal_progress_m=float(goal_distance[0] - goal_distance[-1]),
            matched_dx_m=float(displacement[-1, 0]),
            matched_dy_m=float(displacement[-1, 1]),
            matched_max_abs_dy_m=float(np.max(np.abs(displacement[:, 1]))),
            matched_stability=margin_stats(frames[:length]),
            matched_forecast_errors=forecast_errors(
                [f for f in forecast if f["target_s"] <= shared_times[-1] + 1e-9]
            ),
            matched_absolute_actuator_work_j=frames[length - 1]["absolute_actuator_work_j"],
        )
        report["cases"][label] = result
        predictions.extend(forecast)
        stability_frames.extend(frames)
        episodes.append(support)
    with TemporaryDirectory(dir=destination) as temp:
        staging = Path(temp)
        for name, rows in (
            ("predictions", predictions),
            ("matched_paths", paths),
            ("stability_frames", stability_frames),
            ("stability_episodes", episodes),
        ):
            write_csv(staging / f"{name}.csv", rows)
        (staging / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False, default=lambda v: v.item()) + "\n", encoding="utf-8"
        )
        for path in staging.iterdir():
            path.replace(destination / path.name)
    print(destination / "summary.json", flush=True)


if __name__ == "__main__":
    main()

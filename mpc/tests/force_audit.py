"""Replay the motion-based force observer and score it against archived physical loads."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from mpc.force_observer import ForceObserver
from mpc.observation import RobotObservation
from mpc.trials import OUTPUT_ROOT, output_dir


def replay_estimates(observer, times, qpos, qvel, targets):
    """Estimate from motion only. targets[i] was executed from times[i-1] to times[i]."""
    observer.reset()
    previous = RobotObservation(times[0], qpos[0], qvel[0])
    centers = [observer.estimate.center_N.copy()]
    radii = [observer.estimate.radius_N]
    for i in range(1, len(times)):
        current = RobotObservation(times[i], qpos[i], qvel[i])
        estimate = observer.update(previous, targets[i], current)
        centers.append(estimate.center_N.copy())
        radii.append(estimate.radius_N)
        previous = current
    return np.array(centers), np.array(radii)


def read_loads(folder, times, physics_dt, substeps):
    """Read ground truth for scoring after the entire causal replay has finished."""
    with np.load(folder / "trajectory.npz") as trace:
        force = trace["wind_force_N"][:, :2]
        samples = trace["wind_sample_time_s"]
    expected = times[:-1, None] + physics_dt * np.arange(substeps)
    np.testing.assert_allclose(samples, expected.ravel(), rtol=0., atol=1e-9)
    if force.shape != (samples.size, 2) or not np.isfinite(force).all():
        raise ValueError(f"Invalid horizontal force record at {folder}")
    return force.reshape(-1, substeps, 2).mean(axis=1)


def score(estimate, measured, min_force):
    error = estimate - measured
    error_norm = np.linalg.norm(error, axis=1)
    rmse = float(np.sqrt(np.mean(error_norm**2)))
    true_norm = np.linalg.norm(measured, axis=1)
    zero_rmse = float(np.sqrt(np.mean(true_norm**2)))
    est_norm = np.linalg.norm(estimate, axis=1)
    eligible = (true_norm >= min_force) & (est_norm >= min_force)
    if np.any(eligible):
        cosine = np.sum(measured[eligible] * estimate[eligible], axis=1) / (true_norm[eligible] * est_norm[eligible])
        angle = float(np.mean(np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))))
    else:
        angle = None
    return dict(intervals=len(measured), mean_vector_error_xy_N=error.mean(axis=0).tolist(),
                mean_error_magnitude_N=float(error_norm.mean()), vector_rmse_N=rmse,
                zero_prediction_vector_rmse_N=zero_rmse, rmse_reduction_vs_zero_N=zero_rmse - rmse,
                measured_force_above_angle_threshold=int(np.count_nonzero(true_norm >= min_force)),
                angle_scored_intervals=int(np.count_nonzero(eligible)), mean_angle_error_deg=angle,
                estimate_rms_N=float(np.sqrt(np.mean(est_norm**2))))


def plot_hypotheses(path, times, measured, centers, scenarios, metadata):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The step lines cover the complete executed interval, including the final 20 ms.
    measured = np.vstack((measured, measured[-1]))
    centers = np.vstack((centers, centers[-1]))
    bounds = np.stack((scenarios.min(axis=1), scenarios.max(axis=1)))
    bounds = np.concatenate((bounds, bounds[:, -1:]), axis=1)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8., 5.4))
    for axis, dim, label in zip(axes, range(2), ("x", "y")):
        band = axis.fill_between(times, bounds[0, :, dim], bounds[1, :, dim], step="post",
                                 facecolor="#80bad2", alpha=.45, label="Range of six sampled torso forces")
        reference, = axis.step(times, measured[:, dim], where="post", color="#aa471b", lw=1.65,
                               label="Measured net aerodynamic force (interval mean)")
        center, = axis.step(times, centers[:, dim], where="post", color="#135578", lw=1.5,
                            label="Estimated equivalent torso force")
        axis.axhline(0., color="#787878", linewidth=.6, zorder=0)
        axis.set_ylabel(f"World $F_{label}$ (N)")
        axis.grid(axis="y", alpha=.2)
        axis.spines[["right", "top"]].set_visible(False)
    axes[-1].set_xlabel("Simulation time (s)")
    axes[-1].set_xlim(times[0], times[-1])
    condition = "Wind disabled" if metadata["drag_model"] == "none" else f"Vortex scale {metadata['wind_scale']:g}"
    fig.suptitle(f"Feedback MPC force estimates   |   {condition}, seed {metadata['seed']}",
                 x=.10, y=.98, ha="left", fontsize=13, fontweight="bold")
    fig.legend(handles=[reference, center, band], loc="lower left", bbox_to_anchor=(.09, .005),
               ncol=1, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.10, right=.98, top=.89, bottom=.23, hspace=.18)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def audit(folder, min_force, figure=None):
    metadata = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    with np.load(folder / "trajectory.npz") as trace:
        times, qpos, qvel, targets = (trace[key] for key in ("time", "qpos", "qvel", "ctrl"))
    dt = metadata["control_dt_s"]
    physics_dt = metadata["physics_dt_s"]
    substeps = round(dt / physics_dt)
    if len(times) < 2:
        raise ValueError(f"At least one executed interval is required at {folder}")
    np.testing.assert_allclose(dt, substeps * physics_dt, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.diff(times), dt, atol=1e-9, rtol=0)
    model = mujoco.MjModel.from_binary_path(str(folder / "model.mjb"))
    np.testing.assert_allclose(model.opt.timestep, physics_dt, atol=1e-12, rtol=0)
    observer = ForceObserver(model, control_dt=dt)
    try:
        centers, radii = replay_estimates(observer, times, qpos, qvel, targets)
    finally:
        observer.close()
    measured = read_loads(folder, times, physics_dt, substeps)
    online_error = None
    sampled_range = None
    if metadata.get("controller_metadata", {}).get("force_observer"):
        plans = json.loads((folder / "planner.json").read_text(encoding="utf-8"))
        np.testing.assert_allclose([p["time_s"] for p in plans], times[:-1], atol=1e-9, rtol=0)
        logged_centers = np.array([p["force_observer"]["center_xy_N"] for p in plans])
        logged_radii = np.array([p["force_observer"]["radius_N"] for p in plans])
        online_error = dict(center_N=float(np.max(np.abs(centers[:-1] - logged_centers))),
                            radius_N=float(np.max(np.abs(radii[:-1] - logged_radii))))
        np.testing.assert_allclose(centers[:-1], logged_centers, atol=1e-7, rtol=0)
        np.testing.assert_allclose(radii[:-1], logged_radii, atol=1e-7, rtol=0)
        scenarios = np.array([p["hypothesis_torso_forces_xy_N"] for p in plans])
        if scenarios.shape != (len(measured), 6, 2):
            raise ValueError(f"Expected six recorded torso forces per planning instant at {folder}")
        below = measured < scenarios.min(axis=1)
        above = measured > scenarios.max(axis=1)
        sampled_range = dict(intervals=len(measured), net_force_below_range_by_axis_xy=below.sum(axis=0).tolist(),
                             net_force_above_range_by_axis_xy=above.sum(axis=0).tolist(),
                             net_force_inside_both_component_ranges=int(np.count_nonzero(~np.any(below | above, axis=1))))
        if figure is not None:
            plot_hypotheses(figure, times, measured, logged_centers, scenarios, metadata)
    windows = {"all": np.ones(len(measured), dtype=bool), "first_1s": times[1:] <= times[0] + 1. + 1e-9}
    if metadata["failure_reason"] == "pelvis_height_or_tilt_limit":
        windows["final_0.4s_before_fall"] = times[:-1] >= times[-1] - .4 - 1e-9
    scores = {}
    for name, possible in windows.items():
        if np.any(possible):
            scores[name] = {"estimate_at_interval_end": score(centers[1:][possible], measured[possible], min_force),
                            "forecast_at_interval_start": score(centers[:-1][possible], measured[possible], min_force)}
    records = []
    for i, reference in enumerate(measured):
        records.append(dict(recording=folder.as_posix(), interval=i, start_s=times[i], end_s=times[i+1],
                            forecast_x_N=centers[i, 0], forecast_y_N=centers[i, 1], forecast_radius_N=radii[i],
                            estimate_x_N=centers[i+1, 0], estimate_y_N=centers[i+1, 1],
                            estimate_radius_N=radii[i+1], measured_mean_net_x_N=reference[0],
                            measured_mean_net_y_N=reference[1]))
    no_wind = metadata["drag_model"] == "none"
    if no_wind and np.any(measured):
        raise ValueError(f"Nonzero archived aerodynamic load for disabled drag at {folder}")
    mode = metadata.get("controller_metadata", {}).get("wind_prediction")
    summary = dict(recording=folder.as_posix(), scenario=metadata["scenario"], seed=metadata["seed"],
                   recorded_controller_wind_prediction=mode, observer_center_used_by_controller=mode == "feedback_force",
                   wind_scale=metadata["wind_scale"], failure_reason=metadata["failure_reason"],
                   elapsed_s=float(times[-1] - times[0]), control_dt_s=dt, physics_dt_s=physics_dt,
                   max_abs_online_replay_error=online_error, sampled_component_ranges=sampled_range,
                   hypothesis_figure=figure.name if figure else None,
                   zero_wind_false_force_rms_N=scores["all"]["estimate_at_interval_end"]["estimate_rms_N"]
                   if no_wind else None, windows=scores)
    return records, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, nargs="+", required=True, metavar="DIR")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "feedback_force" / "audit")
    parser.add_argument("--min-angle-force", type=float, default=1.,
                        help="Minimum magnitude of both vectors for angular error in N")
    parser.add_argument("--plot-recording", type=Path, help="feedback_force recording to plot in force_hypotheses.png; "
                        "automatically selected when exactly one such recording is supplied")
    args = parser.parse_args(argv)
    if not np.isfinite(args.min_angle_force) or args.min_angle_force <= 0:
        parser.error("--min-angle-force must be positive and finite")
    feedback = [f for f in args.recordings if json.loads((f / "summary.json").read_text(encoding="utf-8"))
                .get("controller_metadata", {}).get("wind_prediction") == "feedback_force"]
    plot_recording = args.plot_recording or (feedback[0] if len(feedback) == 1 else None)
    if plot_recording is not None and plot_recording.resolve() not in {f.resolve() for f in feedback}:
        parser.error("--plot-recording must identify a feedback_force case supplied in --recordings")
    destination = output_dir(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    summary = dict(force_units="N in world XY", angle_threshold_N=args.min_angle_force, recordings=[],
                   timing="The forecast holds the observer center from the interval start. "
                          "The estimate uses motion through the interval end. "
                          "Only the feedback_force controller used this center in the recorded episode.",
                   reference="Mean net horizontal aerodynamic force on all bodies over each executed interval. "
                             "The observer fits a horizontal force at the torso. Distributed drag, torques, "
                             "and contact-model errors can affect agreement.")
    with TemporaryDirectory(dir=destination) as temp:
        staging = Path(temp)
        with (staging / "frames.csv").open("w", newline="", encoding="utf-8") as out:
            writer = None
            for folder in args.recordings:
                figure = staging / "force_hypotheses.png" if (plot_recording is not None and
                                                            folder.resolve() == plot_recording.resolve()) else None
                rows, result = audit(folder, args.min_angle_force, figure)
                summary["recordings"].append(result)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                scores = result["windows"]["all"]["forecast_at_interval_start"]
                print(f"{folder}: {scores['intervals']} intervals, forecast RMSE "
                      f"{scores['vector_rmse_N']:.3f} N vs {scores['zero_prediction_vector_rmse_N']:.3f} N for zero",
                      flush=True)
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for artifact in staging.iterdir():
            artifact.replace(destination / artifact.name)


if __name__ == "__main__":
    main()

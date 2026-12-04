"""Compare DIAL-MPC wind predictions in the same unknown evaluation vortex."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mpc.trials import OUTPUT_ROOT, REPO, add_trial_arguments, output_dir, run_trial, trial_settings


# The DIAL optimizer appends its incumbent to the requested random samples.
CASES = {
    "original": {"wind_prediction": "none", "action_selection": "weighted_mean"},
    "matched_zero": {"samples": 19, "action_selection": "best_sample", "wind_prediction": "none"},
    "six_wind": {"samples": 19, "action_selection": "best_sample", "wind_prediction": "six_hypotheses",
                 "hypothesis_speeds_mps": [2., 6., 10.]},
    "feedback_force": {"samples": 19, "action_selection": "best_sample", "wind_prediction": "feedback_force"},
    "zero_center_force": {"samples": 19, "action_selection": "best_sample", "wind_prediction": "zero_center_force"},
    "wide_zero": {"samples": 119, "action_selection": "best_sample", "wind_prediction": "none"},
}


def prediction_snapshot(plan, measured_force_xy):
    counts = np.asarray(plan["candidate_predicted_fall_counts"])
    snapshot = {
        "time_s": plan["time_s"], "horizon_s": plan["horizon_s"],
        "candidates": len(counts), "wind_scenarios": plan["wind_hypothesis_count"],
        "candidates_with_no_predicted_fall": int(np.count_nonzero(counts == 0)),
        "candidates_predicted_to_fall_in_every_scenario": int(np.count_nonzero(counts == plan["wind_hypothesis_count"])),
        "selected_index": plan["selected_candidate_index"],
        "selected_predicted_falls": sum(plan["selected_predicted_falls_by_wind"]),
        "selected_predicted_exits": sum(plan["selected_predicted_exits_by_wind"]),
        "selected_divergent": sum(plan["selected_divergent_by_wind"]),
        "assumed_torso_forces_xy_N": plan["hypothesis_torso_forces_xy_N"],
        "measured_net_drag_xy_N_at_plan_start": measured_force_xy.tolist(),
    }
    if "force_observer" in plan:
        snapshot["estimated_equivalent_force_xy_N"] = plan["force_observer"]["center_xy_N"]
        snapshot["applied_hypothesis_center_xy_N"] = plan["hypothesis_center_xy_N"]
    return snapshot


def check_force_scenarios(plans, mode, candidate_count):
    """Verify the executed study used the declared causal force center and sampling budget."""
    estimates, radii = [], []
    for plan in plans:
        estimate = plan["force_observer"]
        measured_center = np.asarray(estimate["center_xy_N"])
        applied_center = measured_center if mode == "feedback_force" else np.zeros(2)
        forces = np.asarray(plan["hypothesis_torso_forces_xy_N"])
        if forces.shape != (6, 2) or plan["candidate_count"] != candidate_count or plan["wind_hypothesis_count"] != 6:
            raise ValueError(f"Expected {candidate_count} candidate motions evaluated under six force hypotheses")
        np.testing.assert_allclose(applied_center, plan["hypothesis_center_xy_N"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(forces.mean(axis=0), applied_center, atol=1e-10, rtol=0)
        np.testing.assert_allclose(np.linalg.norm(forces - applied_center, axis=1), estimate["radius_N"], atol=1e-9, rtol=0)
        estimates.append(measured_center)
        radii.append(estimate["radius_N"])
    return dict(mean_inferred_force_xy_N=np.mean(estimates, axis=0).tolist(),
                mean_sample_radius_N=float(np.mean(radii)))


def report(out, scenario, cases):
    """Check paired plant conditions and summarize near-termination predictions."""
    shared = None
    rows = {}
    for case in cases:
        folder = out / case / scenario
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        plans = json.loads((folder / "planner.json").read_text(encoding="utf-8"))
        condition = {key: summary[key] for key in (
            "scenario", "seed", "requested_duration_s", "goal_xy_m", "goal_radius_m", "control_dt_s",
            "physics_dt_s", "floor_bounds_xy_m", "wind_scale", "wind_field", "wind_config", "drag_model",
            "surface_model", "disturbances")}
        condition["model_sha256"] = hashlib.sha256((folder / "model.mjb").read_bytes()).hexdigest()
        with np.load(folder / "trajectory.npz") as trajectory:
            condition["initial_qpos"] = trajectory["qpos"][0].tolist()
            condition["initial_qvel"] = trajectory["qvel"][0].tolist()
            elapsed = float(trajectory["time"][-1])
            if len(plans) + 1 != len(trajectory["time"]):
                raise ValueError(f"{case} has inconsistent planning and physics frame counts")
            np.testing.assert_allclose([p["time_s"] for p in plans], trajectory["time"][:-1], atol=1e-9, rtol=0)
            substeps = round(summary["control_dt_s"] / summary["physics_dt_s"])
            np.testing.assert_allclose(trajectory["wind_sample_time_s"][::substeps], trajectory["time"][:-1],
                                       atol=1e-9, rtol=0)
            measured_forces = trajectory["wind_force_N"][::substeps, :2]
            tilt = float(np.degrees(np.arccos(np.clip(trajectory["upright"][-1], -1., 1.))))
            height = float(trajectory["qpos"][-1, 2])
        if shared is not None and shared != condition:
            raise ValueError(f"{case} used a different evaluation plant, starting state or task")
        shared = condition
        if summary["failure_reason"] not in (None, "pelvis_height_or_tilt_limit", "left_test_region"):
            raise ValueError(f"{case} did not produce a physical trial outcome")
        row = {key: summary[key] for key in (
            "elapsed_simulation_s", "failure_reason", "first_upright_goal_entry_s", "forward_progress_m",
            "lateral_displacement_world_y_m", "terminal_goal_distance_m", "planner_mean_seconds", "max_drag_force_N")}
        row.update(terminal_pelvis_height_m=height, terminal_pelvis_tilt_deg=tilt)
        if case in ("feedback_force", "zero_center_force"):
            metadata = summary["controller_metadata"]
            if metadata["wind_prediction"] != case or metadata["external_load_access"] != "none":
                raise ValueError(f"Unexpected controller mode or access to external loads in {case}")
            row["force_sampling"] = check_force_scenarios(plans, case, metadata["config"]["samples"] + 1)
        if plans and "selected_predicted_falls_by_wind" in plans[-1]:
            row["initial_assumed_torso_force_peak_N"] = float(np.linalg.norm(
                plans[0]["hypothesis_torso_forces_xy_N"], axis=1).max())
            row["initial_measured_horizontal_drag_N"] = float(np.linalg.norm(measured_forces[0]))
            row["final_horizon_snapshots"] = [prediction_snapshot(p, force) for p, force in zip(plans, measured_forces)
                                              if p["time_s"] + p["horizon_s"] >= elapsed - 1e-9]
        rows[case] = row
    output = out / "comparison.json"
    output.write_text(json.dumps({"evaluation": shared, "cases": rows}, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_trial_arguments(parser, default_controller=REPO / "mpc" / "tests" / "configs" / "g1_steering.json")
    parser.add_argument("--cases", nargs="+", choices=CASES,
                        default=["original", "matched_zero", "six_wind"],
                        help="wide_zero is an additional 120-rollout, zero-wind control")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wind-scale", type=float, default=1., help="Scale of the evaluation vortex")
    parser.add_argument("--output", type=Path, help="Defaults to a study directory under outputs/experiments/dial_mpc")
    parser.add_argument("--report-only", action="store_true", help="Check and compare existing recordings")
    args = parser.parse_args(argv)
    cases = list(dict.fromkeys(args.cases))
    study = "feedback_force" if any(case in ("feedback_force", "zero_center_force") for case in cases) else "six_wind"
    out = output_dir(args.output or OUTPUT_ROOT / study)
    scenario = "tornado" if args.wind_scale else "calm"
    if args.report_only:
        report(out, scenario, cases)
        return
    settings = trial_settings(args)
    for case in cases:
        path, result = run_trial(scenario, args.wind_scale, args.seed, settings, out / case,
                                 controller_overrides=CASES[case])
        reason = result["failure_reason"]
        if reason not in (None, "pelvis_height_or_tilt_limit", "left_test_region"):
            raise RuntimeError(f"{case} has no physical outcome: {reason} ({path})")
        print(f"{case}: {result['elapsed_simulation_s']:.2f} s; goal entry = "
              f"{result['first_upright_goal_entry_s']}; termination = {reason}; {path}", flush=True)


if __name__ == "__main__":
    main()

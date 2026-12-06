"""Test the 10 m force-observed walker at selected uniform crosswind speeds."""

import argparse
import json
import math
from pathlib import Path

from mpc.trials import DEFAULT_CONTROLLER, OUTPUT_ROOT, output_dir, run_trial, trial_settings


def score_trial(summary, speed):
    field = summary["wind_field"]
    if (field["kind"] != "uniform" or tuple(field["velocity_mps"]) != (0., speed, 0.)
            or field["scale"] != 1. or summary["wind_scale"] != 1. or summary["drag_model"] != "surface"):
        raise ValueError("Expected uniform world +Y wind at the specified speed on the aerodynamic surface")
    failure = summary["failure_reason"]
    if failure not in (None, "pelvis_height_or_tilt_limit", "left_test_region"):
        raise ValueError(f"Invalid physical trial: {failure}")
    if any(summary["mujoco_warning_counts"]) or (failure is None and not summary["completed_requested_duration"]):
        raise ValueError("Incomplete simulation or MuJoCo warning")
    reached = summary["first_upright_goal_entry_s"] is not None
    return {
        "speed_mps": speed,
        "passed": reached and summary["completed_requested_duration"] and failure is None,
        "failure_reason": failure,
        "survived_to_limit": summary["completed_requested_duration"],
        "first_upright_goal_entry_s": summary["first_upright_goal_entry_s"],
        "elapsed_s": summary["elapsed_simulation_s"],
        "closest_upright_goal_distance_m": summary["minimum_upright_goal_distance_m"],
        "terminal_goal_distance_m": summary["terminal_goal_distance_m"],
        "peak_net_drag_force_N": summary["max_drag_force_N"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speeds", type=float, nargs="+", required=True, metavar="M/S",
                        help="Steady wind speeds in m/s directed along world +Y")
    parser.add_argument("--seed", type=int, default=7, help="MPC sampling seed (default 7)")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "side_wind")
    args = parser.parse_args(argv)
    if args.seed < 0 or any(not math.isfinite(v) or v < 0. for v in args.speeds):
        parser.error("Wind speeds and seed must be finite and nonnegative")
    root = output_dir(args.output)
    settings = trial_settings(argparse.Namespace(duration=65., goal_offset=(10., 0.), goal_radius=.10,
                                               controller_config=DEFAULT_CONTROLLER, surface_patches=4096))
    speeds = sorted(set(abs(v) for v in args.speeds))
    labels = [str(speed).removesuffix(".0") for speed in speeds]
    rows = []
    for speed, label in zip(speeds, labels):
        case_root = root / f"speed_{label}_mps" / f"seed_{args.seed}"
        folder, summary = run_trial("side_wind", 1., args.seed, settings, case_root, side_wind_mps=speed)
        row = score_trial(summary, speed)
        row["recording"] = folder.relative_to(root).as_posix()
        rows.append(row)
        outcome = "passed" if row["passed"] else row["failure_reason"] or "goal missed"
        print(f"{speed:g} m/s: {outcome}, ended at {row['elapsed_s']:.2f} s, "
              f"distance remaining {row['terminal_goal_distance_m']:.3f} m.", flush=True)

    highest = max((row["speed_mps"] for row in rows if row["passed"]), default=None)
    next_failure = min((row["speed_mps"] for row in rows if not row["passed"]
                        and highest is not None and row["speed_mps"] > highest), default=None)
    report = {
        "seed": args.seed, "goal_offset_xy_m": settings["goal_offset"], "goal_radius_m": settings["goal_radius"],
        "time_limit_s": settings["duration"], "wind_direction_world": [0., 1., 0.],
        "success_definition": "Upright entry into the goal disk and survival through the full time limit.",
        "highest_tested_passing_speed_mps": highest, "next_tested_failure_above_mps": next_failure,
        "trials": rows,
    }
    report_dir = root / "reports" / f"seed_{args.seed}"
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"speeds_{'_'.join(labels)}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Highest tested passing speed: {highest} m/s. Results: {path}", flush=True)


if __name__ == "__main__":
    main()

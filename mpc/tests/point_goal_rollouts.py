"""Change only the rollout load model in the archived direct point-goal walking task."""

import argparse
import json
from pathlib import Path

from mpc.trials import OUTPUT_ROOT, REPO, output_dir, run_trial, trial_settings
from .six_wind import report


TASKS = {"short": (0.50, 4., 8), "long": (10., 65., 4)}
MODES = {"baseline": "none", "feedback_force": "feedback_force"}


def check_pair(root, cases, scenario="tornado"):
    nominal = None
    for case in cases:
        summary = json.loads((root / case / scenario / "summary.json").read_text(encoding="utf-8"))
        metadata = summary["controller_metadata"]
        config = metadata["config"].copy()
        if (config.pop("wind_prediction") != MODES[case] or config["objective"] != "point_goal_work"
                or metadata["action_selection"] != "weighted_mean" or metadata["external_load_access"] != "none"):
            raise ValueError(f"Unexpected control configuration in {case}")
        if nominal is not None and config != nominal:
            raise ValueError(f"{case} differs from its paired controller in settings beyond wind prediction")
        nominal = config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--models", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-wind", action="store_true", help="Disable physical wind and injected loads. Keep the planner settings unchanged.")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "point_goal_rollouts")
    parser.add_argument("--report-only", action="store_true", help="Verify and summarize completed episodes")
    args = parser.parse_args(argv)
    out = output_dir(args.output)
    cases = list(dict.fromkeys(args.models))
    scenario, scale = ("calm", 0.) if args.no_wind else ("tornado", 1.)
    for task in dict.fromkeys(args.tasks):
        task_root = out / task
        if args.no_wind:
            task_root = task_root / "no_wind"
        if args.report_only:
            check_pair(task_root, cases, scenario)
            report(task_root, scenario, cases)
            continue
        distance, duration, threads = TASKS[task]
        settings = trial_settings(argparse.Namespace(duration=duration, goal_offset=(distance, 0.),
                                  goal_radius=.10, controller_config=REPO / "mpc" / "tests" / "configs" / "g1_demo.json",
                                  surface_patches=4096))
        for case in cases:
            config = dict(objective="point_goal_work", work_weight=.01, action_selection="weighted_mean",
                          wind_prediction=MODES[case], threads=threads)
            path, result = run_trial(scenario, scale, args.seed, settings, task_root / case,
                                     controller_overrides=config)
            if result["failure_reason"] not in (None, "left_test_region", "pelvis_height_or_tilt_limit"):
                raise RuntimeError(f"Trial failed to produce a physical outcome: {path}: {result['failure_reason']}")
            print(f"{task}/{case}: first upright entry {result['first_upright_goal_entry_s']} s, "
                  f"final distance {result['terminal_goal_distance_m']:.3f} m, "
                  f"end {result['elapsed_simulation_s']:.2f} s ({result['failure_reason'] or 'time limit'}).", flush=True)


if __name__ == "__main__":
    main()

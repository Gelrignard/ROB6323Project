"""Run the 10 m goal-steering walker with motion-inferred force predictions."""

import argparse
from pathlib import Path

from .trials import DEFAULT_CONTROLLER, OUTPUT_ROOT, output_dir, run_trial, trial_settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", nargs="+", type=float, default=[.25, .5],
                        help="Wind speed multipliers on the evaluation robot (0 disables wind)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "force_steering")
    args = parser.parse_args(argv)
    out = output_dir(args.output)
    settings = trial_settings(argparse.Namespace(duration=65., goal_offset=(10., 0.), goal_radius=.10,
                                               controller_config=DEFAULT_CONTROLLER, surface_patches=4096))
    for scale in dict.fromkeys(args.scales):
        scenario = "calm" if scale == 0. else "tornado"
        for seed in dict.fromkeys(args.seeds):
            folder = out / f"scale_{scale:g}" / f"seed_{seed}" / "feedback_force"
            path, result = run_trial(scenario, scale, seed, settings, folder)
            reason = result["failure_reason"]
            if reason not in (None, "pelvis_height_or_tilt_limit", "left_test_region"):
                raise RuntimeError(f"Incomplete physical trial at {path}: {reason}")
            print(f"{path}: first upright goal entry {result['first_upright_goal_entry_s']} s, "
                  f"distance remaining {result['terminal_goal_distance_m']:.3f} m, "
                  f"ended at {result['elapsed_simulation_s']:.2f} s ({reason or 'time limit'}).", flush=True)


if __name__ == "__main__":
    main()

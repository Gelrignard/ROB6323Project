"""Run reproducible G1 controller trials and store their recordings under outputs/."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mujoco
import numpy as np

from .run import DEFAULT_CONTROLLER, run_case


REPO = Path(__file__).resolve().parents[1]
OUTPUTS = REPO / "outputs"
OUTPUT_ROOT = OUTPUTS / "dial_mpc"


def output_dir(path):
    """Resolve a destination within the repository's git-ignored outputs tree."""
    path = (REPO / Path(path)).resolve()
    if not path.is_relative_to(OUTPUTS.resolve()) or path == OUTPUTS.resolve():
        raise ValueError(f"Choose a directory below {OUTPUTS} for generated experiment files: {path}")
    return path


def add_trial_arguments(parser, *, default_controller=DEFAULT_CONTROLLER):
    parser.add_argument("--duration", type=float, default=65., help="Episode time limit in simulated seconds")
    parser.add_argument("--goal-offset", nargs=2, type=float, default=(10., 0.), metavar=("DX", "DY"),
                        help="World-frame displacement from the initial pelvis in metres")
    parser.add_argument("--goal-radius", type=float, default=.10, help="Goal-disk radius in metres")
    parser.add_argument("--controller-config", type=Path, default=default_controller,
                        help="DIAL-MPC configuration JSON")
    parser.add_argument("--surface-patches", type=int, default=4096, help="Maximum wind force quadrature patches")


def trial_settings(args):
    goal = np.asarray(args.goal_offset, dtype=float)
    if goal.shape != (2,) or not np.isfinite(goal).all():
        raise ValueError("Goal offset must contain two finite coordinates")
    if not all(math.isfinite(v) and v > 0 for v in (args.duration, args.goal_radius)):
        raise ValueError("Duration and goal radius must be finite and positive")
    if args.surface_patches < 1:
        raise ValueError("Surface patch count must be positive")
    config = Path(args.controller_config).resolve(strict=True)
    if not isinstance(json.loads(config.read_text(encoding="utf-8")), dict):
        raise ValueError(f"Expected a controller configuration object in {config}")
    return dict(duration=float(args.duration), goal_offset=goal.tolist(), goal_radius=float(args.goal_radius),
                controller_config=str(config), surface_patches=int(args.surface_patches))


def _source_digest():
    """Invalidate simulated recordings if the controller or plant implementation changes."""
    sources = [REPO / "mpc" / f"{name}.py" for name in (
        "controller", "dial", "observation", "reference", "run", "wind_hypotheses", "force_observer", "point_goal")]
    sources.extend(REPO / "sim_env" / f"{name}.py" for name in (
        "config", "disturbances", "g1_model", "g1_physics", "g1_replay", "gait", "surface_drag", "wind", "wind_fields"))
    sources.append(REPO / "sim_env" / "models" / "unitree_g1" / "g1.xml")
    digest = hashlib.sha256()
    for path in sources:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _read_completed(case_dir, request):
    required = ("experiment_trial.json", "summary.json", "trajectory.npz", "model.mjb", "planner.json")
    if not all((case_dir / name).is_file() for name in required):
        raise FileExistsError(f"Incomplete existing recording at {case_dir}. Use a fresh output directory.")
    if json.loads((case_dir / required[0]).read_text(encoding="utf-8")) != request:
        raise FileExistsError(f"Recording at {case_dir} uses different settings or code. Use a fresh output directory.")
    return case_dir, json.loads((case_dir / "summary.json").read_text(encoding="utf-8"))


def run_trial(scenario, scale, seed, settings, output_root, *, controller_overrides=None, side_wind_mps=None):
    """Run a single physical episode or reuse a matching, completed recording."""
    if scenario not in ("calm", "tornado", "side_wind") or not math.isfinite(scale) or scale < 0:
        raise ValueError("Expected a supported wind scenario and a finite nonnegative wind scale")
    if scenario == "side_wind":
        if scale != 1 or side_wind_mps is None or not math.isfinite(side_wind_mps) or side_wind_mps < 0:
            raise ValueError("Uniform side wind requires scale 1 and a finite nonnegative speed in m/s")
    elif side_wind_mps is not None:
        raise ValueError("side_wind_mps applies only to the side_wind scenario")
    if scenario == "calm" and scale != 0:
        raise ValueError("The native no-wind condition requires scale zero")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    root = output_dir(output_root)
    case_dir = output_dir(root / scenario)
    config = json.loads(Path(settings["controller_config"]).read_text(encoding="utf-8"))
    if controller_overrides:
        config.update(controller_overrides)
    request = {**settings, "controller_config": config, "scenario": scenario, "wind_scale": float(scale),
               "seed": int(seed), "source_sha256": _source_digest(), "mujoco_version": mujoco.__version__,
               "numpy_version": np.__version__}
    if side_wind_mps is not None:
        request["side_wind_mps"] = float(side_wind_mps)
    if case_dir.exists():
        return _read_completed(case_dir, request)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".trial-") as tmp:
        # Record with the same configuration that is saved in the manifest.
        config_copy = Path(tmp) / "controller.json"
        config_copy.write_text(json.dumps(config), encoding="utf-8")
        options = dict(settings, controller_config=str(config_copy), wind_scale=float(scale), seed=int(seed),
                       output=tmp, video=False, disturbance_strength=0., side_wind_mps=side_wind_mps)
        run_case(SimpleNamespace(**options), scenario)
        staged = Path(tmp) / scenario
        (staged / "experiment_trial.json").write_text(json.dumps(request, indent=2, allow_nan=False),
                                                      encoding="utf-8")
        try:
            staged.rename(case_dir)
        except OSError:
            if not case_dir.is_dir():
                raise
            # A concurrent invocation may already have published this trial.
    return _read_completed(case_dir, request)

"""Measure the highest tested vortex speed at which the G1 reaches its goal and survives."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from sim_env.config import DEFAULT_TORNADO
from sim_env.wind import local_to_world
from sim_env.wind_fields import WindFieldConfig, make_wind_field

from .common import OUTPUT_ROOT, add_trial_arguments, output_dir, run_trial, trial_settings


VORTEX = WindFieldConfig(kind="tornado")
UNIT_PEAK_MPS = VORTEX.scale * math.hypot(VORTEX.tangential_speed_mps, VORTEX.inflow_speed_mps)
DEFAULT_SCALES = (0., .25, .5, .75, 1.)
PHYSICAL_FAILURES = {"pelvis_height_or_tilt_limit", "left_test_region"}
DEMO_CONFIG = Path(__file__).resolve().parents[2] / "mpc" / "tests" / "configs" / "g1_demo.json"


def effective_controller(config):
    # The demo profile enumerates the G1 defaults except for its episode length;
    # steering also has a turn bound. A test checks these against the live controller.
    defaults = json.loads(DEMO_CONFIG.read_text(encoding="utf-8"))
    defaults.update(duration=6., max_turn_per_step=.12, goal_radius=.10)
    return {**defaults, **config, "weights": {**defaults["weights"], **config.get("weights", {})}}


def requested_controller(settings):
    config = json.loads(Path(settings["controller_config"]).read_text(encoding="utf-8"))
    config.update(duration=max(config.get("duration", 0.), settings["duration"]),
                  goal_offset=settings["goal_offset"], goal_radius=settings["goal_radius"])
    return effective_controller(config)


def score_recording(folder, summary, settings, controller, scale, seed):
    """Validate a physical recording and evaluate local air speed at each archived CoM."""
    metadata = summary["controller_metadata"]
    expected_case = "calm" if scale == 0. else "tornado"
    if (summary["seed"] != seed or summary["scenario"] != expected_case
            or not math.isclose(scale, summary["wind_scale"], rel_tol=1e-10, abs_tol=1e-12)):
        raise ValueError("recorded scenario, seed or wind scale differs from the requested trial")
    if (metadata.get("reference_mode") != "goal_steering" or metadata.get("external_load_access") != "none"
            or effective_controller(metadata["config"]) != controller):
        raise ValueError("recording uses a different controller configuration or mode")
    if (summary["requested_duration_s"] != settings["duration"]
            or summary["goal_offset_xy_m"] != settings["goal_offset"]
            or summary["goal_radius_m"] != settings["goal_radius"]):
        raise ValueError("recorded goal, radius or time limit differs from the requested task")
    if summary["disturbances"]["config"]["enabled"] or summary["disturbances"]["events"]:
        raise ValueError("vortex sweep does not include injected impulses")
    if any(summary["mujoco_warning_counts"]):
        raise ValueError("MuJoCo reported a simulation warning")
    model_file = folder / "model.mjb"
    if not model_file.is_file() or not model_file.stat().st_size:
        raise ValueError("missing or empty recorded model.mjb")
    if scale:
        field = summary["wind_field"]
        keys = ("kind", "center_m", "core_radius_m", "scale", "tangential_speed_mps", "inflow_speed_mps")
        expected = asdict(VORTEX)
        expected["center_m"] = list(VORTEX.center_m)
        surface = summary["surface_model"]
        available_patches = surface["source_triangles"] - surface["degenerate_triangles_skipped"]
        if (summary["drag_model"] != "surface" or any(field[k] != expected[k] for k in keys)
                or summary["wind_config"]["patch_origin_m"] != list(DEFAULT_TORNADO.patch_origin_m)
                or surface["air_density_kg_m3"] != DEFAULT_TORNADO.air_density_kg_m3
                or surface["pressure_coefficient"] != 1.
                or surface["quadrature_patches"] != min(settings["surface_patches"], available_patches)):
            raise ValueError("recorded vortex field, patch origin or surface model differs from the sweep")
    elif summary["drag_model"] != "none":
        raise ValueError("zero-scale reference requires disabled aerodynamic loads")

    reason = summary["failure_reason"]
    if reason is not None and reason not in PHYSICAL_FAILURES:
        raise ValueError(reason)
    with np.load(folder / "trajectory.npz") as log:
        time = log["time"]
        com = log["wind_com_m"]
        load_time = log["wind_sample_time_s"]
        forces = log["wind_force_N"]
        qpos, qvel, upright = log["qpos"], log["qvel"], log["upright"]
    duration = float(time[-1]) if len(time) else 0.
    dt, control_dt = summary["physics_dt_s"], summary["control_dt_s"]
    if (time.ndim != 1 or load_time.ndim != 1 or not all(math.isfinite(x) and x > 0 for x in (dt, control_dt))
            or len(time) < 2 or not math.isclose(duration, summary["elapsed_simulation_s"], abs_tol=1e-8)
            or not np.allclose(time, np.arange(len(time))*control_dt, rtol=0, atol=1e-8)
            or len(load_time) != round(duration / dt) or not len(load_time)
            or not np.allclose(load_time, np.arange(len(load_time))*dt, rtol=0, atol=1e-8)
            or com.shape != (len(load_time), 3) or forces.shape != com.shape
            or qpos.shape[0] != len(time) or qvel.shape[0] != len(time) or upright.shape != time.shape
            or not all(np.isfinite(x).all() for x in (com, forces, qpos, qvel, upright))):
        raise ValueError("incomplete or nonfinite trajectory or physics-tick wind recording")
    completed = reason is None and duration + 1e-8 >= settings["duration"]
    if summary["completed_requested_duration"] != completed or (reason is None and not completed):
        raise ValueError("incomplete recording or inconsistent termination metadata")
    if len(time) - 1 > math.ceil(settings["duration"] / control_dt - 1e-9):
        raise ValueError("recording exceeds the requested time limit")

    goal_xy = qpos[0, :2] + settings["goal_offset"]
    if not np.allclose(goal_xy, summary["goal_xy_m"], atol=1e-9, rtol=0):
        raise ValueError("recorded start and world goal disagree")
    lower, upper = summary["floor_bounds_xy_m"]
    inside = np.all((qpos[:, :2] >= lower) & (qpos[:, :2] <= upper), axis=1)
    distance = np.linalg.norm(qpos[:, :2] - goal_xy, axis=1)
    hits = np.flatnonzero(inside & (qpos[:, 2] >= .45) & (upright >= .5) & (distance <= settings["goal_radius"]))
    hit = float(time[hits[0]]) if hits.size else None
    if hit != summary["first_upright_goal_entry_s"] or bool(hits.size) != summary["goal_success"]:
        raise ValueError("goal-entry summary disagrees with the recorded pelvis path")
    peak_force = float(np.max(np.linalg.norm(forces, axis=1)))
    if not math.isclose(peak_force, summary["max_drag_force_N"], rel_tol=1e-8, abs_tol=1e-9):
        raise ValueError("peak force differs from archived physics samples")
    if scale:
        world = com.copy()
        world[:, :2] = local_to_world(com[:, :2], DEFAULT_TORNADO)
        # The static vortex is time independent, so one vectorized evaluation covers every tick.
        air = scale * make_wind_field(VORTEX)(world, 0.)
        peak_com_speed = float(np.linalg.norm(air, axis=1).max())
    else:
        if peak_force > 0.:
            raise ValueError("unexpected aerodynamic force in the zero-wind trial")
        peak_com_speed = 0.

    scores = dict(status="pass" if hit is not None and reason is None else "fail",
                  reached_goal=hit is not None, survived_to_limit=reason is None,
                  first_upright_goal_entry_s=hit, elapsed_s=duration, terminal_goal_distance_m=float(distance[-1]),
                  max_ambient_speed_at_com_mps=peak_com_speed, peak_aerodynamic_force_n=peak_force,
                  reason=reason or ("goal_missed" if hit is None else ""))
    physical_task = (hashlib.sha256(model_file.read_bytes()).hexdigest(), summary["actuation"],
                     control_dt, dt, summary["floor_bounds_xy_m"])
    return scores, physical_task, (qpos[0].tolist(), qvel[0].tolist())


def summarize(trials, scales, seeds, min_rate):
    levels = []
    for scale in scales:
        rows = [r for r in trials if r["wind_scale"] == scale]
        count = sum(r["status"] == "pass" for r in rows)
        failed = sum(r["status"] == "fail" for r in rows)
        complete = count + failed == len(seeds)
        rate = count / len(seeds) if complete else None
        status = ("pass" if rate >= min_rate else "fail") if complete else "incomplete"
        levels.append(dict(wind_scale=scale, field_peak_mps=scale * UNIT_PEAK_MPS,
                           expected_trials=len(seeds), passed_trials=count, failed_trials=failed,
                           incomplete_trials=len(seeds) - count - failed, success_rate=rate, status=status))
    passes = [r["wind_scale"] for r in levels if r["status"] == "pass"]
    fails = [r["wind_scale"] for r in levels if r["status"] == "fail"]
    highest = max(passes, default=None)
    next_failure = min((s for s in fails if highest is not None and s > highest), default=None)
    complete = all(r["status"] != "incomplete" for r in levels)
    nonmonotonic = highest is not None and any(s < highest for s in fails)
    if not complete:
        interpretation = "incomplete_grid"
    elif nonmonotonic:
        interpretation = "passing_level_above_failing_level"
    elif highest is None:
        interpretation = "no_tested_level_passed"
    elif next_failure is None:
        interpretation = "highest_tested_level_passed"
    else:
        interpretation = "pass_and_failure_bracket_on_tested_grid"
    return dict(grid_complete=complete, interpretation=interpretation, nonmonotonic=nonmonotonic,
                highest_tested_passing_scale=highest,
                highest_tested_passing_field_peak_mps=None if highest is None else highest * UNIT_PEAK_MPS,
                next_higher_tested_failing_scale=next_failure,
                next_higher_tested_failing_field_peak_mps=None if next_failure is None else next_failure * UNIT_PEAK_MPS,
                levels=levels)


def indexed_recordings(folders, scales, seeds):
    result = {}
    for folder in folders:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        matches = [s for s in scales if math.isclose(s, summary["wind_scale"], rel_tol=1e-10, abs_tol=1e-12)]
        seed = summary["seed"]
        if len(matches) != 1 or seed not in seeds:
            raise ValueError(f"{folder} has a seed or scale outside the requested grid")
        key = (matches[0], seed)
        if key in result:
            raise ValueError(f"duplicate recording for scale {key[0]}, seed {seed}")
        result[key] = folder, summary
    return result


def write_rows(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_trial_arguments(parser)
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--scales", "--wind-scales", type=float, nargs="+", help="wind multipliers (default 0 .25 .5 .75 1)")
    grid.add_argument("--peak-speeds-mps", type=float, nargs="+", help="vortex magnitudes in m/s at the core radius")
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 8, 9])
    parser.add_argument("--min-success-rate", type=float, default=1., help="required fraction of seeds in (0,1]")
    parser.add_argument("--recordings", "--runs", type=Path, nargs="+", help="score existing case directories on the requested grid")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "max_wind")
    args = parser.parse_args(argv)
    scales = sorted(args.scales or DEFAULT_SCALES) if args.peak_speeds_mps is None else sorted(
        value / UNIT_PEAK_MPS for value in args.peak_speeds_mps)
    if any(not math.isfinite(s) or s < 0 for s in scales) or any(
            math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12) for a, b in zip(scales, scales[1:])):
        parser.error("wind levels must be distinct, finite and nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or not 0 < args.min_success_rate <= 1:
        parser.error("seeds must be distinct nonnegative integers and min-success-rate must be in (0,1]")
    try:
        settings = trial_settings(args)
        controller = requested_controller(settings)
        output = output_dir(args.output)
        archives = indexed_recordings(args.recordings, scales, args.seeds) if args.recordings else None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    output.mkdir(parents=True, exist_ok=True)
    trials = []
    task = None
    initial_states = {}
    for scale in scales:
        for seed in args.seeds:
            row = dict(wind_scale=scale, field_peak_mps=scale * UNIT_PEAK_MPS, seed=seed,
                       source_run="", status="incomplete", reason="", reached_goal=None, survived_to_limit=None,
                       first_upright_goal_entry_s=None, elapsed_s=None, terminal_goal_distance_m=None,
                       max_ambient_speed_at_com_mps=None, peak_aerodynamic_force_n=None)
            try:
                if archives is None:
                    folder, summary = run_trial("calm" if scale == 0 else "tornado", scale, seed, settings,
                                                output / "runs" / f"scale_{scale}" / f"seed_{seed}")
                else:
                    if (scale, seed) not in archives:
                        raise ValueError("missing recording for expected scale and seed")
                    folder, summary = archives[scale, seed]
                row["source_run"] = str(folder)
                scores, physical_task, start = score_recording(folder, summary, settings, controller, scale, seed)
                if task is not None and physical_task != task:
                    raise ValueError("recorded robot, actuation, timing or arena differs across the sweep")
                if start != initial_states.setdefault(seed, start):
                    raise ValueError("paired seed has different initial states")
                task = physical_task
                row.update(scores)
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError, BadZipFile, EOFError) as exc:
                row["reason"] = str(exc)
                print(f"Scale {scale}, seed {seed} incomplete: {exc}", flush=True)
            trials.append(row)
    report = summarize(trials, scales, args.seeds, args.min_success_rate)
    report.update(seeds=args.seeds, min_success_rate=args.min_success_rate, settings=settings,
                  effective_controller_config=controller,
                  seed_role="MPC sampling seed. The initial pose and prescribed vortex are deterministic.",
                  trial_pass_definition="Upright goal entry at least once and survival through the requested duration.",
                  speed_definition="Vortex peak magnitude at the core radius. Local ambient speed is evaluated at each logged CoM.",
                  zero_wind_baseline="Native calm run with aerodynamic loads disabled.",
                  field_config=asdict(VORTEX), patch_origin_m=DEFAULT_TORNADO.patch_origin_m,
                  trial_file="trials.csv")
    write_rows(output / "trials.csv", trials)
    write_rows(output / "levels.csv", report["levels"])
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['interpretation']}; highest passing field peak (m/s) = {report['highest_tested_passing_field_peak_mps']}")
    print(output / "summary.json")
    return 0 if report["grid_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Run fresh G1 MPC walking episodes in steady, uniform world +Y wind."""

import argparse
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from experiments.dial_mpc import stability
from experiments.experiment_3_margin import geometry
from experiments.wind_sweep.protocol import DEFAULT_DATA, DURATION_S, METHODS, WIND_SPEEDS
from mpc.controller import DIALController
from mpc.observation import RobotObservation
from mpc.trials import REPO, _source_digest
from sim_env.g1_physics import G1PhysicsEnv
from sim_env.wind_fields import WindFieldConfig, make_wind_field


PRESETS = {
    "dial_mpc": REPO / "mpc/tests/configs/g1_demo.json",
    "current_mpc": REPO / "mpc/configs/g1_steering_force.json",
}
CONTROL_DT = 0.02
PHYSICS_DT = 0.002
FLOOR_BOUNDS = ((-50., -50.), (50., 50.))
ROLLING_OFFSET = (2., 0.)
FRAME_FIELDS = ("time_s", "x_m", "y_m", "signed_margin_m", "loaded_contacts",
                "com_x_m", "com_y_m", "com_z_m", "com_vx_mps", "com_vy_mps",
                "loaded_contacts_xy_m", "left_loaded", "right_loaded")


def run_settings(method, preset):
    config = json.loads(preset.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a controller configuration object in {preset}")
    config["duration"] = DURATION_S
    if method == "dial_mpc":
        if config.get("goal_offset") is not None:
            raise ValueError("The straight DIAL baseline requires a preset without goal_offset")
    else:
        config["goal_offset"] = list(ROLLING_OFFSET)
    digest = hashlib.sha256(_source_digest().encode("ascii"))
    for path in (Path(__file__), Path(stability.__file__), Path(geometry.__file__)):
        digest.update(path.read_bytes())
    return dict(controller_config=config, planned_duration_s=DURATION_S, control_dt_s=CONTROL_DT,
                physics_dt_s=PHYSICS_DT, floor_bounds_xy_m=[list(xy) for xy in FLOOR_BOUNDS],
                drag_model="surface", surface_max_patches=4096, wind_direction_world=[0., 1., 0.],
                source_sha256=digest.hexdigest(), numpy_version=np.__version__,
                mujoco_version=mujoco.__version__)


def record_frame(env, root, floor, feet):
    data, model = env.data, env.model
    result = stability.measure(model, data, root, floor, feet, include_contact_details=True)
    loaded = result["loaded_foot_ids"]
    margin = result["signed_margin_m"] if loaded else None
    if loaded and not np.isfinite(margin):
        raise ValueError("Nonfinite capture margin with loaded support")
    return dict(time_s=round(float(data.time), 9), x_m=float(data.qpos[0]), y_m=float(data.qpos[1]),
                signed_margin_m=margin, loaded_contacts=result["loaded_contacts"],
                com_x_m=result["com_x_m"], com_y_m=result["com_y_m"], com_z_m=result["com_z_m"],
                com_vx_mps=result["com_vx_mps"], com_vy_mps=result["com_vy_mps"],
                loaded_contacts_xy_m=json.dumps(result["loaded_contacts_xy_m"], separators=(",", ":")),
                left_loaded=int(feet[0] in loaded), right_loaded=int(feet[1] in loaded))


def landing_count(frames, field):
    # Count landings only after an observed stance and liftoff. The first
    # loaded frame during startup alone does not indicate a walking step.
    contacts = [frame[field] for frame in frames]
    if not any(contacts):
        return 0
    after_first_stance = contacts[contacts.index(1):]
    return sum(not before and after for before, after in zip(after_first_stance, after_first_stance[1:]))


def simulate(method, speed, seed, settings, preset_name):
    frames = []
    reason = None
    metadata = dict(settings=settings, preset=preset_name)
    try:
        field = make_wind_field(WindFieldConfig(kind="uniform", velocity_mps=(0., speed, 0.)))
        env = G1PhysicsEnv(wind_scale=1., wind_field=field, drag_model="surface",
                           surface_max_patches=settings["surface_max_patches"],
                           control_dt=CONTROL_DT, physics_dt=PHYSICS_DT, floor_bounds=FLOOR_BOUNDS)
        with closing(DIALController(env, settings["controller_config"])) as controller:
            pose = controller.initial_qpos
            env.reset(qpos=pose, base_xy=pose[:2])
            controller.reset(seed=seed)
            metadata.update(initial_qpos=env.data.qpos.tolist(), initial_qvel=env.data.qvel.tolist())
            root, floor = env.profile.root_body_id, env.model.geom("test_floor").id
            feet = tuple(env.model.body(f"{side}_ankle_roll_link").id for side in ("left", "right"))
            frames.append(record_frame(env, root, floor, feet))
            reason = env.failure_reason()
            for i in range(round(DURATION_S / CONTROL_DT)):
                if reason:
                    break
                observation = RobotObservation.from_data(env.data)
                if method == "current_mpc":
                    controller.reference.goal_xy = observation.qpos[:2] + ROLLING_OFFSET
                env.step_joint_targets(controller.act(observation))
                expected_time = (i + 1) * CONTROL_DT
                if np.any(env.data.warning.number) or abs(env.data.time - expected_time) > 1e-9:
                    raise RuntimeError(f"MuJoCo warning or unexpected time at control step {i + 1}")
                frames.append(record_frame(env, root, floor, feet))
                reason = env.failure_reason()
                if (i + 1) % 50 == 0:
                    print(f"  {method}, {speed:g} m/s, seed {seed}: {env.data.time:.0f}/{DURATION_S:g} s",
                          flush=True)
        landings = [landing_count(frames, field_name) for field_name in ("left_loaded", "right_loaded")]
        dx = frames[-1]["x_m"] - frames[0]["x_m"]
        metadata.update(landings_left_right=landings, forward_displacement_m=dx)
        if reason is None and dx <= 0:
            reason = "no_net_forward_progress"
        if reason is None and min(landings) == 0:
            reason = "missing_foot_landings"
        status = "failed" if reason else "passed"
    except Exception as exc:
        # A bad plan, bad integration or failed measurement is an error record,
        # so reporting cannot silently turn a numerical failure into a fall.
        status, reason = "error", f"{type(exc).__name__}: {exc}"
    return frames, dict(method=method, wind_mps=speed, episode=str(seed), status=status,
                        elapsed_s=frames[-1]["time_s"] if frames else 0.,
                        reason=reason, metadata=metadata)


def existing_result(folder, method, speed, seed, settings):
    record = folder / "episode.json"
    if not record.is_file() or not (folder / "frames.csv").is_file():
        raise FileExistsError(f"Incomplete recording in {folder}. Choose a fresh --data directory.")
    episode = json.loads(record.read_text(encoding="utf-8"))
    if ((episode.get("method"), episode.get("wind_mps"), episode.get("episode")) !=
            (method, speed, str(seed)) or episode.get("metadata", {}).get("settings") != settings):
        raise FileExistsError(f"Different configuration or source in {folder}. Choose a fresh --data directory.")
    if episode.get("status") not in ("passed", "failed", "error"):
        raise ValueError(f"Invalid recorded status in {record}")
    return episode


def run_one(data_dir, method, speed, seed, settings, preset_name):
    speed_label = str(int(speed)) if float(speed).is_integer() else str(speed)
    folder = data_dir / method / f"wind_{speed_label}" / f"seed_{seed}"
    if folder.exists():
        return existing_result(folder, method, speed, seed, settings)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".run-", dir=folder.parent) as tmp:
        staged = Path(tmp) / "episode"
        staged.mkdir()
        frames, episode = simulate(method, speed, seed, settings, preset_name)
        with (staged / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FRAME_FIELDS)
            writer.writeheader()
            writer.writerows(frames)
        (staged / "episode.json").write_text(json.dumps(episode, indent=2, allow_nan=False) + "\n",
                                              encoding="utf-8")
        try:
            staged.rename(folder)
        except OSError:
            if not folder.is_dir():
                raise
            return existing_result(folder, method, speed, seed, settings)
    return episode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=tuple(m for m in METHODS if m in PRESETS),
                        default=list(PRESETS), help="MPC methods to run")
    parser.add_argument("--speeds", nargs="+", type=float, default=WIND_SPEEDS,
                        help=f"Constant ambient crosswinds in m/s (default: {', '.join(map(str, WIND_SPEEDS))})")
    parser.add_argument("--seed", type=int, default=7, help="Controller sampling seed and episode ID")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Root of the comparison data")
    parser.add_argument("--dial-config", type=Path, default=PRESETS["dial_mpc"])
    parser.add_argument("--current-config", type=Path, default=PRESETS["current_mpc"])
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("Expected a nonnegative seed")
    if any(not np.isfinite(speed) or speed < 0 for speed in args.speeds):
        parser.error("Wind speeds must be finite and nonnegative")
    presets = {"dial_mpc": args.dial_config, "current_mpc": args.current_config}
    error = False
    for method in dict.fromkeys(args.methods):
        preset = presets[method]
        settings = run_settings(method, preset)
        for speed in dict.fromkeys(args.speeds):
            print(f"{method}, {speed:g} m/s, seed {args.seed}", flush=True)
            episode = run_one(args.data, method, speed, args.seed, settings, preset.name)
            print(f"  {episode['status']} at {episode['elapsed_s']:g} s"
                  f" {episode.get('reason') or ''}", flush=True)
            error |= episode["status"] == "error"
    return int(error)


if __name__ == "__main__":
    raise SystemExit(main())

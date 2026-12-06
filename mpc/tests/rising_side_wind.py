"""Walk toward a rolling world +X target while a uniform world +Y wind rises in steps."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from mpc.controller import DIALController
from mpc.observation import RobotObservation
from mpc.run import MPC_DIR, _state, json_value
from mpc.trials import OUTPUT_ROOT, output_dir
from sim_env.g1_physics import G1PhysicsEnv
from sim_env.wind_fields import WindFieldConfig, make_wind_field


CROSSWIND_CONTROLLER = MPC_DIR / "configs" / "g1_crosswind_recovery.json"
DEFAULT_LOOKAHEAD_M = 10.


def stages(cap_mps, control_dt, final_hold_s=None):
    if cap_mps < 0:
        raise ValueError("Wind speed cap must be nonnegative")
    for speed in (*range(0, cap_mps, 2), cap_mps):
        duration = 2. if speed == 0 else 1.30
        if speed == cap_mps and final_hold_s is not None:
            if not np.isfinite(final_hold_s) or final_hold_s < duration:
                raise ValueError("The final hold must cover at least the usual stage duration")
            duration = final_hold_s
        steps = round(duration / control_dt)
        if not np.isclose(steps * control_dt, duration, rtol=0, atol=1e-12):
            raise ValueError("Each wind stage must contain an integer number of control steps")
        yield speed, steps


def run(seed, cap_mps, output, controller_config=CROSSWIND_CONTROLLER, final_hold_s=None, *,
        lookahead_m=DEFAULT_LOOKAHEAD_M, straight_line=True):
    if not np.isfinite(lookahead_m) or lookahead_m <= 0:
        raise ValueError("Forward lookahead must be finite and positive")
    schedule = list(stages(cap_mps, .02, final_hold_s))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty trial directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    env = G1PhysicsEnv(wind_scale=1., control_dt=.02, physics_dt=.002, drag_model="surface",
                       surface_max_patches=4096, floor_bounds=((-50., -50.), (50., 50.)))
    offset = np.array([lookahead_m, 0.])
    config = json.loads(Path(controller_config).read_text(encoding="utf-8"))
    config.update(goal_offset=offset.tolist(), duration=sum(n for _, n in schedule) * env.control_dt)
    controller = DIALController(env, config)
    stage_rows, applied_wind, rolling_targets, joint_targets = [], [], [], []
    reason = None
    outcome = "cap_completed"
    try:
        env.reset(qpos=controller.initial_qpos, base_xy=controller.initial_qpos[:2])
        controller.reset(seed=seed)
        mujoco.mj_saveModel(env.model, str(output / "model.mjb"), None)
        frames = [_state(env)]
        origin_xy = frames[0]["qpos"][:2].copy()
        for speed, steps in schedule:
            field = make_wind_field(WindFieldConfig(kind="uniform", velocity_mps=(0., speed, 0.)))
            env.wind_field = field
            first = len(frames) - 1
            print(f"Starting {speed} m/s at {env.data.time:.2f} s ({steps} control intervals)", flush=True)
            for step in range(steps):
                observation = RobotObservation.from_data(env.data)
                target = observation.qpos[:2] + offset
                if straight_line:
                    target[1] = origin_xy[1]
                controller.reference.goal_xy = target.copy()
                try:
                    command = controller.act(observation)
                    env.step_joint_targets(command)
                    reason = env.failure_reason()
                except (ValueError, RuntimeError, FloatingPointError) as exc:
                    reason = str(exc)
                    outcome = "integration_or_controller_error"
                    break
                frames.append(_state(env))
                rolling_targets.append(target)
                joint_targets.append(command.copy())
                applied_wind.append(field(observation.qpos[:3], observation.time))
                if reason:
                    outcome = "fall" if reason == "pelvis_height_or_tilt_limit" else "other_physical_failure"
                    break
                if (step + 1) % 25 == 0:
                    print(f"{speed} m/s at {env.data.time:.2f} s, x={env.data.qpos[0]:.3f} m", flush=True)
            recorded = frames[first:]
            contacts = np.array([f["foot_contact"] for f in recorded])
            delta = recorded[-1]["qpos"][:2] - recorded[0]["qpos"][:2]
            row = dict(speed_mps=speed, start_s=recorded[0]["time"], end_s=recorded[-1]["time"],
                       completed_upright=(len(recorded)-1 == steps and reason is None),
                       planned_intervals=steps, integrated_intervals=len(recorded)-1,
                       forward_progress_m=delta[0], lateral_displacement_m=delta[1],
                       landings_left_right=(~contacts[:-1] & contacts[1:]).sum(axis=0))
            stage_rows.append(row)
            if reason is not None:
                break
    finally:
        controller.close()
    trajectory = {k: np.array([f[k] for f in frames]) for k in frames[0]}
    trajectory.update(rolling_target_xy_m=np.array(rolling_targets).reshape(-1, 2),
                      ambient_wind_mps=np.array(applied_wind).reshape(-1, 3),
                      joint_target_rad=np.array(joint_targets).reshape(-1, env.model.nu))
    np.savez_compressed(output / "trajectory.npz", **trajectory)
    last_full = next((r["speed_mps"] for r in reversed(stage_rows) if r["completed_upright"]), None)
    forward_stages = [r["speed_mps"] for r in stage_rows if r["completed_upright"]
                      and r["forward_progress_m"] > 0 and np.all(r["landings_left_right"] > 0)]
    report = dict(outcome=outcome, failure_reason=reason, seed=seed, elapsed_s=frames[-1]["time"],
                  fall_wind_speed_mps=(stage_rows[-1]["speed_mps"] if outcome == "fall" else None),
                  last_full_stage_upright_mps=last_full, cap_mps=cap_mps, stages=stage_rows,
                  highest_completed_walking_stage_mps=max(forward_stages, default=None),
                  walking_stage_definition="Upright through the stage, positive net forward displacement "
                                           "and at least one recorded landing of each foot.",
                  warmup_s=2., speed_increment_mps=2., stage_duration_s=1.30,
                  final_stage_duration_s=schedule[-1][1] * env.control_dt,
                  controller_preset=Path(controller_config).name,
                  commanded_footstep_duration_s=controller.reference.config.step_duration,
                  wind_direction_world=[0., 1., 0.],
                  lookahead_m=lookahead_m, target_lateral_mode="initial_line" if straight_line else "follow_pelvis",
                  task_origin_world_xy_m=origin_xy, fixed_line_y_world_m=origin_xy[1] if straight_line else None,
                  rolling_target_offset_world_xy_m=None if straight_line else offset,
                  control_dt_s=env.control_dt, physics_dt_s=env.physics_dt, floor_bounds_xy_m=env.floor_bounds,
                  surface_drag=env.drag_metadata(), controller_config=controller.config,
                  record_convention="State i and rolling target i precede control interval i. "
                                    "Wind and joint target i act until state i+1.")
    (output / "summary.json").write_text(json.dumps(report, default=json_value, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(f"{outcome} at {report['elapsed_s']:.2f} s. Fall wind: {report['fall_wind_speed_mps']} m/s. "
          f"Last full upright stage: {last_full} m/s. {output}", flush=True)
    return 1 if outcome == "integration_or_controller_error" else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cap-mps", type=int, default=40, help="Final wind speed in m/s (last increment may be 1 m/s)")
    parser.add_argument("--controller-config", type=Path, default=CROSSWIND_CONTROLLER)
    parser.add_argument("--final-hold-s", type=float, help="Extend the last wind stage to this many simulated seconds")
    parser.add_argument("--lookahead-m", type=float, default=DEFAULT_LOOKAHEAD_M,
                        help="Target distance along world +X from the pelvis (default: %(default)g m)")
    lateral = parser.add_mutually_exclusive_group()
    lateral.add_argument("--straight-line", dest="straight_line", action="store_true",
                         help="Keep the target on the starting pelvis line (task y=0, default)")
    lateral.add_argument("--follow-pelvis", dest="straight_line", action="store_false",
                         help="Move the target laterally with the measured pelvis")
    parser.set_defaults(straight_line=True)
    parser.add_argument("--output", type=Path, help="Empty trial directory below outputs/")
    args = parser.parse_args(argv)
    if args.seed < 0 or args.cap_mps < 0:
        parser.error("Expected a nonnegative seed and nonnegative speed cap")
    if not np.isfinite(args.lookahead_m) or args.lookahead_m <= 0:
        parser.error("--lookahead-m must be finite and positive")
    folder = OUTPUT_ROOT / "rising_side_wind" / args.controller_config.stem / f"seed_{args.seed}"
    if args.cap_mps != 40 or args.final_hold_s is not None:
        folder = folder / f"cap_{args.cap_mps}_mps"
    if args.final_hold_s is not None:
        folder = folder / f"hold_{args.final_hold_s:g}_s"
    mode = "initial_line" if args.straight_line else "follow_pelvis"
    folder = folder / f"{mode}_lookahead_{args.lookahead_m}_m"
    output = args.output or folder
    return run(args.seed, args.cap_mps, output_dir(output), args.controller_config, args.final_hold_s,
               lookahead_m=args.lookahead_m, straight_line=args.straight_line)


if __name__ == "__main__":
    raise SystemExit(main())

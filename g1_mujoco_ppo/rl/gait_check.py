"""Gait check for a Playground G1 joystick checkpoint (stage 0 sanity check).

Rolls out the deterministic policy at fixed velocity commands, 20 s each, and reports per command:
touchdowns per second (both feet), foot chatter (contact or air phases shorter than 60 ms), the median
contact / air phase, tracked forward speed, and whether it fell. Saves a video of each rollout.

    python rl/gait_check.py <checkpoint_dir> [--out DIR] [--env G1JoystickFlatTerrain]
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import mediapy as media
import ffmpeg_setup  # noqa: F401  (ffmpeg for videos on a clean machine)
import numpy as np
from brax.training import networks as brax_networks
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from mujoco_playground import registry

# brax 0.14.1 saves "mean_kernel_init_fn": null but cannot look None up when loading
brax_networks.KERNEL_INITIALIZER.setdefault(None, None)

COMMANDS = {"walk_0.5": [0.5, 0.0, 0.0], "walk_1.0": [1.0, 0.0, 0.0], "stand": [0.0, 0.0, 0.0],
            "turn_left": [0.3, 0.0, 0.5]}


def phases(c, dt):
    """Run lengths (s) of contact (True) and air (False) phases, dropping the first and last run."""
    edges = np.flatnonzero(np.diff(c.astype(int))) + 1
    runs = np.split(c, edges)[1:-1]
    return [(bool(r[0]), len(r) * dt) for r in runs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--env", default="G1JoystickFlatTerrain")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args()
    ckpt = Path(a.ckpt).resolve()                                  # orbax needs an absolute path
    if not (ckpt / "ppo_network_config.json").exists():        # a run's checkpoints dir -> latest step
        ckpt = sorted([p for p in ckpt.iterdir() if p.is_dir() and p.name.isdigit()], key=lambda p: int(p.name))[-1]
    out = Path(a.out or ckpt.parent.parent / f"gait_check_{ckpt.name}")
    out.mkdir(parents=True, exist_ok=True)

    cfg = registry.get_default_config(a.env)
    cfg.push_config.enable = False                                 # no random pushes in the check
    env = registry.load(a.env, config=cfg)
    policy = jax.jit(ppo_ckpt.load_policy(ckpt, deterministic=True))
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    m = env.mj_model
    sens = [m.sensor_adr[m.sensor(f"{g}_floor_found").id] for g in ("left_foot", "right_foot")]
    dt, n = env.dt, int(a.seconds / env.dt)
    report = {"checkpoint": str(ckpt)}
    for name, cmd in COMMANDS.items():
        state = reset(jax.random.PRNGKey(0))
        rng = jax.random.PRNGKey(1)
        traj, contact, vx, fell = [], [], [], None
        for i in range(n):
            state.info["command"] = jp.array(cmd)
            state.info["step"] = jp.zeros_like(state.info["step"])     # stop command resampling
            rng, k = jax.random.split(rng)
            act, _ = policy(state.obs, k)
            state = step(state, act)
            traj.append(state)
            contact.append(np.asarray(state.data.sensordata[jp.array(sens)]) > 0)
            vx.append(float(env.get_local_linvel(state.data, "pelvis")[0]))
            if float(state.done) > 0:
                fell = i * dt
                break
        c = np.array(contact)
        T = len(c) * dt
        td = sum(int(np.sum(np.diff(c[:, f].astype(int)) == 1)) for f in range(2))
        ph = [p for f in range(2) for p in phases(c[:, f], dt)]
        stance = [d for on, d in ph if on]
        swing = [d for on, d in ph if not on]
        short = sum(d < 0.06 for _, d in ph)
        report[name] = dict(command=cmd, seconds=round(T, 2), fell_at_s=fell, touchdowns_per_s=round(td / T, 2),
                            short_phases_lt_60ms=int(short), short_phase_share=round(short / max(len(ph), 1), 3),
                            median_stance_s=round(float(np.median(stance)), 3) if stance else None,
                            median_swing_s=round(float(np.median(swing)), 3) if swing else None,
                            mean_vx=round(float(np.nanmean(vx[int(2 / dt):])), 3) if len(vx) > 2 / dt else None)
        print(name, report[name], flush=True)
        frames = env.render(traj[::2], height=360, width=640, camera="track")
        media.write_video(out / f"{name}.mp4", frames, fps=1.0 / dt / 2)
    (out / "gait_check.json").write_text(json.dumps(report, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()

"""Watch our PPO policy LIVE while it trains, with a ramping side wind.

Runs in its own process next to train.py. Every episode it loads the newest checkpoint
from runs/g1_ppo/ckpt, walks the commanded circle, and ramps a constant-direction
horizontal wind until the robot falls. The overlay shows which checkpoint is playing
and the wind speed each checkpoint fell at, so you can see robustness improve.

    python live_view.py
    python live_view.py --speed 0.5 --turn 0.5 --wind-dir 90 --wind-rate 1.0
"""
import argparse
import re
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from g1_wind.g1_env import FRAME_SKIP, G1WalkEnv
from g1_wind.wind import WindRamp, beaufort

STEP_RE = re.compile(r"rl_model_(\d+)_steps\.zip$")


def newest_checkpoint(ckpt_dir):
    best = None
    for f in ckpt_dir.glob("rl_model_*_steps.zip"):
        m = STEP_RE.search(f.name)
        if m and (ckpt_dir / f"rl_model_vecnormalize_{m.group(1)}_steps.pkl").exists():
            n = int(m.group(1))
            if best is None or n > best[0]:
                best = (n, f, ckpt_dir / f"rl_model_vecnormalize_{m.group(1)}_steps.pkl")
    return best


def load_policy(zip_path, norm_path):
    for _ in range(5):  # the file may still be being written
        try:
            model = PPO.load(zip_path, device="cpu")
            norm = VecNormalize.load(str(norm_path), DummyVecEnv([lambda: G1WalkEnv()]))
            norm.training = False
            return lambda o: model.predict(norm.normalize_obs(o), deterministic=True)[0]
        except Exception:
            time.sleep(1.0)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/g1_ppo")
    p.add_argument("--speed", type=float, default=0.5)
    p.add_argument("--turn", type=float, default=0.5)
    p.add_argument("--wind-dir", type=float, default=90.0, help="direction wind blows toward (deg from +x)")
    p.add_argument("--wind-rate", type=float, default=1.0, help="wind increase (m/s per second)")
    p.add_argument("--max-wind", type=float, default=40.0, help="stop the episode if it survives this")
    args = p.parse_args()

    ckpt_dir = Path(args.run) / "ckpt"
    env = G1WalkEnv(target_speed=args.speed, target_turn=args.turn)
    wind = WindRamp(env.model, args.wind_dir, args.wind_rate)
    pelvis = env.model.body("pelvis").id
    dt = env.model.opt.timestep * FRAME_SKIP

    policy, loaded_steps, history = None, None, []

    def new_episode():
        nonlocal policy, loaded_steps
        ck = newest_checkpoint(ckpt_dir)
        if ck and ck[0] != loaded_steps:
            pol = load_policy(ck[1], ck[2])
            if pol:
                policy, loaded_steps = pol, ck[0]
                print(f"Loaded checkpoint at {loaded_steps:,} steps")
        wind.reset()
        return env.reset()[0]

    obs = new_episode()
    peak = 0.0
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = pelvis
        viewer.cam.distance, viewer.cam.elevation = 4.0, -30
        while viewer.is_running():
            t0 = time.time()
            wind.update(env.data.time)
            action = policy(obs) if policy else np.zeros(env.nu)
            obs, _, terminated, _, _ = env.step(action)   # ignore 20 s time limit: run until it falls
            forces = wind.part_forces(env.data)
            drag = float(forces.sum(0) @ wind.dir)
            peak = max(peak, drag)

            wind.draw(viewer, env.data, pelvis, forces)
            ck = f"{loaded_steps:,} steps" if loaded_steps else "none yet (holding pose)"
            left = [f"checkpoint  {ck}",
                    f"wind  {wind.speed:5.1f} m/s  ({beaufort(wind.speed)})",
                    f"drag  {drag:5.0f} N",
                    "", "falls (checkpoint -> wind):"]
            left += [f"  {s/1e6:5.1f}M -> {w:4.1f} m/s, {f:3.0f} N" for s, w, f in history[-8:]]
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                              "\n".join(left), None))

            if terminated or wind.speed >= args.max_wind:
                tag = "fell" if terminated else "survived"
                history.append((loaded_steps or 0, wind.speed, peak))
                print(f"[{ck}] {tag} at wind {wind.speed:.1f} m/s ({beaufort(wind.speed)}), peak drag {peak:.0f} N")
                obs, peak = new_episode(), 0.0
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    main()

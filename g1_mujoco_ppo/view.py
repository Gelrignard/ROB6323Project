"""Watch the G1 in the interactive MuJoCo viewer.

    python view.py                       # no policy: holds the default standing pose
    python view.py --run runs/g1_ppo     # run a trained policy
    python view.py --run runs/g1_ppo --speed 0.5 --turn 0.5   # walk a circle of radius 1 m
    python view.py --run runs/g1_ppo --wind 30
"""
import argparse
import time
from pathlib import Path

import mujoco.viewer
import numpy as np

from g1_wind.g1_env import FRAME_SKIP, G1WalkEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="training output folder with model.zip + vecnormalize.pkl")
    p.add_argument("--speed", type=float, default=0.5)
    p.add_argument("--turn", type=float, default=0.0,
                   help="yaw rate (rad/s); circle radius = speed / turn")
    p.add_argument("--wind", type=float, default=0.0)
    args = p.parse_args()

    env = G1WalkEnv(target_speed=args.speed, target_turn=args.turn, wind_max=args.wind)
    policy = None
    if args.run:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        run = Path(args.run)
        model = PPO.load(run / "model", device="cpu")
        norm = VecNormalize.load(str(run / "vecnormalize.pkl"),
                                 DummyVecEnv([lambda: G1WalkEnv()]))
        norm.training = False
        policy = lambda o: model.predict(norm.normalize_obs(o), deterministic=True)[0]

    obs, _ = env.reset()
    dt = env.model.opt.timestep * FRAME_SKIP
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            t0 = time.time()
            action = policy(obs) if policy else np.zeros(env.nu)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()
            viewer.sync()
            time.sleep(max(0.0, dt - (time.time() - t0)))


if __name__ == "__main__":
    main()

"""Train a PPO walking policy for the Unitree G1.

Examples:
    python train.py                              # 5M steps, random speed/turn commands, no wind
    python train.py --steps 20000000 --wind 30   # longer run with up to 30 N wind gusts
    tensorboard --logdir runs                    # watch progress
"""
import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from g1_wind.g1_env import G1WalkEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=5_000_000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--speed", type=float, default=0.5, help="target forward speed (m/s)")
    p.add_argument("--turn", type=float, default=0.0, help="target yaw rate (rad/s), with --fixed")
    p.add_argument("--fixed", action="store_true", help="train one fixed command instead of random ones")
    p.add_argument("--wind", type=float, default=0.0, help="max wind force on torso (N)")
    p.add_argument("--out", default="runs/g1_ppo")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --fixed trains only the given speed/turn; default trains random commands so one
    # policy can walk straight, turn, or circle on demand.
    env_kwargs = dict(target_speed=args.speed, target_turn=args.turn, wind_max=args.wind,
                      randomize_commands=not args.fixed)
    venv = make_vec_env(G1WalkEnv, n_envs=args.envs, env_kwargs=env_kwargs,
                        vec_env_cls=SubprocVecEnv)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    model = PPO(
        "MlpPolicy", venv,
        n_steps=2048, batch_size=4096, n_epochs=5, learning_rate=3e-4,
        gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
        policy_kwargs=dict(net_arch=[256, 256, 128], log_std_init=-1.0),
        tensorboard_log=str(out.parent), verbose=1, device="cpu",
    )
    ckpt = CheckpointCallback(save_freq=max(500_000 // args.envs, 1), save_path=str(out / "ckpt"),
                              save_vecnormalize=True)
    try:
        model.learn(total_timesteps=args.steps, callback=ckpt, tb_log_name=out.name)
    finally:
        model.save(out / "model")
        venv.save(str(out / "vecnormalize.pkl"))
        venv.close()
        print(f"Saved policy to {out / 'model.zip'}")


if __name__ == "__main__":
    main()

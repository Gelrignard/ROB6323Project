"""Train the G1 wind goal-reaching policy (PPO, asymmetric actor-critic) with MuJoCo Playground / brax.

    python rl/train_wind.py --name stage1_smoke --timesteps 2000000 --envs 512 --evals 2
    python rl/train_wind.py --name stage1 --timesteps 200000000

Every run gets its own folder runs_rl/wind/<date>-<name>/ (never overwritten):
  checkpoints/<step>/   brax checkpoints (one per evaluation)
  progress.jsonl        one line per evaluation: eval (fixed 15 m/s, curriculum off) and training-episode metrics
  tb/                   TensorBoard
  config.json           environment + PPO settings
"""
import argparse
import datetime
import functools
import json
import os
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
os.environ.setdefault("MUJOCO_GL", "egl")

import jax  # noqa: E402
import numpy as np  # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks  # noqa: E402
from brax.training.agents.ppo import train as ppo  # noqa: E402
from mujoco_playground import wrapper  # noqa: E402

import g1_wind_goal as wg  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs_rl" / "wind"


def warm_params(env, ckpt, count=1e6):
    """(normalizer, policy, value) for brax ppo.train(restore_params=...): the joystick policy and its "state"
    statistics; fresh statistics for the new "privileged_state" (count reset so both adapt to the wind task)."""
    import jax.numpy as jnp
    from brax.training import checkpoint
    from brax.training import networks as brax_networks
    from brax.training import types
    from brax.training.acme import running_statistics, specs
    brax_networks.KERNEL_INITIALIZER.setdefault(None, None)
    old_norm, policy, value = checkpoint.load(str(Path(ckpt).resolve()))
    obs = jax.jit(env.reset)(jax.random.PRNGKey(0)).obs
    assert obs["state"].shape == old_norm.mean["state"].shape, (obs["state"].shape, old_norm.mean["state"].shape)
    new = running_statistics.init_state({k: specs.Array(v.shape[-1:], jnp.float32) for k, v in obs.items()})
    mean, std, sv = dict(new.mean), dict(new.std), dict(new.summed_variance)
    mean["state"], std["state"] = old_norm.mean["state"], old_norm.std["state"]
    sv["state"] = old_norm.std["state"] ** 2 * count
    sv["privileged_state"] = jnp.ones_like(sv["privileged_state"]) * count
    norm = new.replace(count=types.UInt64(hi=0, lo=int(count)) if isinstance(new.count, types.UInt64)
                       else jnp.array(count, new.count.dtype), mean=mean, std=std, summed_variance=sv)
    print(f"warm start from {ckpt}: actor + state statistics restored, critic fresh", flush=True)
    return norm, policy, value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--timesteps", type=int, default=200_000_000)
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--evals", type=int, default=11)
    ap.add_argument("--eval-envs", type=int, default=256)
    ap.add_argument("--eval-level", type=float, default=15.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--minibatches", type=int, default=16)
    ap.add_argument("--unroll", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--restore", default=None, help="checkpoint dir to continue from")
    ap.add_argument("--no-dr", action="store_true", help="disable domain randomisation")
    ap.add_argument("--warm-js", default=None,
                    help="Playground G1 joystick checkpoint: initialise the actor (and its input statistics) from it; "
                         "the critic starts fresh")
    ap.add_argument("--entropy", type=float, default=0.005)
    ap.add_argument("--stand-prob", type=float, default=None, help="override task.stand_prob")
    ap.add_argument("--stand-left-gusts", action="store_true", help="standing episodes: wind from the left, gusts on")
    ap.add_argument("--start-level", type=float, default=None, help="override wind.start_level (curriculum floor)")
    ap.add_argument("--dr", choices=("playground", "requested"), default="playground",
                    help="playground: Playground G1 randomisation + motor strength (runs up to v5); requested: only the "
                         "plan's list (friction, masses, motor strength)")
    a = ap.parse_args()

    run = RUNS / f"{datetime.datetime.now():%Y%m%d-%H%M%S}-{a.name}"
    run.mkdir(parents=True, exist_ok=False)
    cfg = wg.default_config()
    if a.stand_prob is not None:
        cfg.task.stand_prob = a.stand_prob
    if a.stand_left_gusts:
        cfg.task.stand_left_gusts = True
    if a.start_level is not None:
        cfg.wind.start_level = a.start_level
    env = wg.G1WindGoal(config=cfg)
    ecfg = wg.default_config()
    ecfg.wind.fixed_level = a.eval_level
    eval_env = wg.G1WindGoal(config=ecfg)

    ppo_cfg = dict(num_timesteps=a.timesteps, num_evals=a.evals, episode_length=cfg.episode_length, num_envs=a.envs,
                   num_eval_envs=a.eval_envs, unroll_length=a.unroll, batch_size=a.batch, num_minibatches=a.minibatches,
                   num_updates_per_batch=4, learning_rate=a.lr, entropy_cost=a.entropy, discounting=0.97, gae_lambda=0.95,
                   clipping_epsilon=0.2, max_grad_norm=1.0, normalize_observations=True, reward_scaling=1.0,
                   action_repeat=1, seed=a.seed, bootstrap_on_timeout=False, log_training_metrics=True,
                   training_metrics_steps=max(a.timesteps // 200, 100_000))
    net = dict(policy_hidden_layer_sizes=(512, 256, 128), value_hidden_layer_sizes=(512, 256, 128),
               policy_obs_key="state", value_obs_key="privileged_state")
    (run / "config.json").write_text(json.dumps(dict(env=cfg.to_dict(), eval_level=a.eval_level, ppo=ppo_cfg,
                                                     network=net, restore=a.restore, dr=None if a.no_dr else a.dr), indent=1,
                                                default=str))

    from tensorboardX import SummaryWriter
    tb = SummaryWriter(str(run / "tb"))
    log = open(run / "progress.jsonl", "a")
    t0 = time.time()

    def progress(step, metrics):
        m = {k: float(np.asarray(v)) for k, v in metrics.items() if np.ndim(v) == 0}
        m["step"], m["wall_s"] = int(step), time.time() - t0
        log.write(json.dumps(m) + "\n")
        log.flush()
        for k, v in m.items():
            tb.add_scalar(k, v, step)
        keys = ("eval/episode_success", "eval/episode_fall", "eval/episode_td_rate", "episode/success", "episode/fall",
                "episode/level", "episode/td_rate", "eval/episode_reward")
        print(f"[{m['wall_s']:6.0f} s] step {step:>11,d} " +
              " ".join(f"{k.split('/')[-1] if 'eval' not in k else 'eval_' + k.split('_', 1)[1]}="
                       f"{m[k]:.3g}" for k in keys if k in m), flush=True)

    restore = {}
    if a.warm_js:
        restore = dict(restore_params=warm_params(env, a.warm_js), restore_value_fn=False)
    train_fn = functools.partial(
        ppo.train, **ppo_cfg, **restore,
        network_factory=functools.partial(ppo_networks.make_ppo_networks, **net),
        wrap_env_fn=wrapper.wrap_for_brax_training,   # default auto-reset: info (curriculum, metrics) persists
        randomization_fn=None if a.no_dr else (wg.domain_randomize_requested if a.dr == "requested"
                                               else wg.domain_randomize),
        save_checkpoint_path=str(run / "checkpoints"), restore_checkpoint_path=a.restore,
        progress_fn=progress)
    print("run:", run, "| devices:", jax.devices(), flush=True)
    train_fn(environment=env, eval_env=eval_env)
    print(f"done in {time.time() - t0:.0f} s -> {run}", flush=True)


if __name__ == "__main__":
    main()

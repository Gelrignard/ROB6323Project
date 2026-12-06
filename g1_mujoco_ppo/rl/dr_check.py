"""Per-environment fall rate under the exact training wrapper (domain randomisation, auto-reset, sampled actions).

    JAX_PLATFORMS=cpu python rl/dr_check.py <checkpoint> [--envs 64] [--seconds 40] [--level 5]

Answers: is the training fall rate an episode-weighted artefact (a few bad environments falling over and over),
and does it come from the domain randomisation (floor friction etc.)?
"""
import argparse
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from brax.training import networks as brax_networks
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from mujoco_playground import wrapper

import g1_wind_goal as wg

brax_networks.KERNEL_INITIALIZER.setdefault(None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--requested", action="store_true", help="use domain_randomize_requested")
    a = ap.parse_args()
    cfg = wg.default_config()
    env = wg.G1WindGoal(config=cfg)
    w = wrapper.wrap_for_brax_training(env, episode_length=cfg.episode_length, action_repeat=1,
                                       randomization_fn=None if a.no_dr else
                                       (lambda m: (wg.domain_randomize_requested if a.requested else wg.domain_randomize)(m, jax.random.split(jax.random.PRNGKey(3),
                                                                                          a.envs))))
    policy = ppo_ckpt.load_policy(Path(a.ckpt).resolve(), deterministic=False)
    s = jax.jit(w.reset)(jax.random.split(jax.random.PRNGKey(0), a.envs))

    @jax.jit
    def step(s, k):
        act, _ = jax.vmap(policy)(s.obs, jax.random.split(k, a.envs))
        return w.step(s, act)

    n = int(a.seconds / env.dt)
    falls, ends, succ = np.zeros(a.envs), np.zeros(a.envs), np.zeros(a.envs)
    key = jax.random.PRNGKey(1)
    for i in range(n):
        key, k = jax.random.split(key)
        s = step(s, k)
        d = np.asarray(s.done) > 0
        falls += d & (np.asarray(s.metrics["fall"]) > 0)
        succ += d & (np.asarray(s.metrics["success"]) > 0)
        ends += d
    fr = None
    if not a.no_dr:
        m, _ = (wg.domain_randomize_requested if a.requested else wg.domain_randomize)(env.mjx_model, jax.random.split(jax.random.PRNGKey(3), a.envs))
        fr = np.asarray(m.pair_friction[:, 0, 0])
        kp = np.asarray(m.actuator_gainprm[:, :, 0]).mean(1) / np.asarray(env.mjx_model.actuator_gainprm[:, 0]).mean()
    print(f"{a.envs} envs, {a.seconds:.0f} s: envs with >= 1 fall: {(falls > 0).mean():.2f}; episodes ended "
          f"{int(ends.sum())}, of which falls {int(falls.sum())} ({falls.sum() / max(ends.sum(), 1):.2f}, the "
          f"episode-weighted training metric); successes {int(succ.sum())}")
    print(f"falls per env: mean {falls.mean():.2f}, max {falls.max():.0f}; envs with 0 falls {(falls == 0).sum()}")
    if fr is not None:
        for lo, hi in ((0.4, 0.55), (0.55, 0.7), (0.7, 0.85), (0.85, 1.01)):
            k_ = (fr >= lo) & (fr < hi)
            print(f"  friction {lo:.2f}-{hi:.2f}: {k_.sum():2d} envs, falls per env {falls[k_].mean():.2f}, "
                  f"share with a fall {(falls[k_] > 0).mean():.2f}")
        print("  corr(falls, kp scale) =", round(float(np.corrcoef(falls, kp)[0, 1]), 2))


if __name__ == "__main__":
    main()

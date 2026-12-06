import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from brax.training import networks as brax_networks
from brax.training.agents.ppo import checkpoint as ppo_ckpt

import contract_eval as ce
import g1_wind_goal as wg

brax_networks.KERNEL_INITIALIZER.setdefault(None, None)
policy = ppo_ckpt.load_policy(Path(sys.argv[1]).resolve(), deterministic=True)
n = 4


def run(env, overrides, label):
    s = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), n))
    s.info.update(overrides(s))

    @jax.jit
    def step(s, k):
        a = jax.vmap(lambda o, kk: policy(o, kk)[0])(s.obs, jax.random.split(k, n))
        s = jax.vmap(env.step)(s, a)
        s.info.update(overrides(s))
        return s
    key = jax.random.PRNGKey(1)
    zs = []
    for i in range(150):
        key, k = jax.random.split(key)
        s = step(s, k)
        zs.append(np.asarray(s.data.qpos[:, 2]))
    zs = np.array(zs)
    print(f"{label:40s} min pelvis z over 3 s: {np.round(zs.min(0), 3)}  cmd obs {np.round(np.asarray(s.obs['state'][0, 9:12]), 2)}")


cfg = wg.default_config()
cfg.wind.fixed_level = 1.0
cfg.latency_prob = 0.0
cfg.task.stand_prob = 0.0
base = wg.G1WindGoal(config=cfg)
ev = ce.EvalEnv(config=cfg)
calm = lambda s: dict(calm=jp.ones(n, bool), wind_u=jp.zeros(n))  # noqa: E731
run(base, calm, "G1WindGoal, goal command")
run(ev, lambda s: dict(calm=jp.ones(n, bool), wind_u=jp.zeros(n), cmd_fixed=jp.tile(jp.array([0.5, 0, 0.]), (n, 1))),
    "EvalEnv, fixed 0.5 m/s command")
run(ev, lambda s: dict(calm=jp.ones(n, bool), wind_u=jp.zeros(n), cmd_fixed=jp.zeros((n, 3))), "EvalEnv, zero command")
for c in ([0.6, 0, 0], [0.3, 0, 0], [0.5, 0, 0.1], [0.5, 0, -0.1]):
    run(ev, lambda s, c=c: dict(calm=jp.ones(n, bool), wind_u=jp.zeros(n), cmd_fixed=jp.tile(jp.array(c, float), (n, 1))),
        f"EvalEnv, command {c}")

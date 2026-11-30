"""Quick checks of the wind goal environment (python tests/smoke_wind_env.py, from the folder root): shapes, NaNs, drag size, XCoM margin, curriculum fields."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jp
import numpy as np

from g1_wind import g1_wind_goal as wg


def run(level, steps=150, calm=False):
    cfg = wg.default_config()
    cfg.wind.fixed_level = level
    cfg.wind.calm_prob = 1.0 if calm else 0.0
    env = wg.G1WindGoal(config=cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    t = time.time()
    s = reset(jax.random.PRNGKey(3))
    s.info["wind_u"] = jp.array(1.0)                 # mean = level
    print("obs sizes:", {k: v.shape for k, v in s.obs.items()}, "action size", env.action_size)
    out = []
    for i in range(steps):
        s = step(s, jp.zeros(env.action_size))
        out.append((float(s.data.qpos[2]), float(jp.linalg.norm(s.info["drag_force"][:2])), float(s.info["xcom"]),
                    float(s.done), float(s.reward)))
        if s.done:
            break
    o = np.array(out)
    print(f"level {level:5.1f} calm={calm}: {len(o)} steps ({time.time() - t:.0f} s incl. jit), height "
          f"{o[0, 0]:.3f}->{o[-1, 0]:.3f}, drag mean {o[:, 1].mean():.1f} N, xcom margin min {o[:, 2].min():.3f} "
          f"median {np.median(o[:, 2]):.3f}, done {o[-1, 3]}, reward sum {o[:, 4].sum():.2f}, "
          f"nan obs {bool(jp.isnan(s.obs['privileged_state']).any())}")
    print("  metrics:", {k: round(float(v), 3) for k, v in s.metrics.items() if not k.startswith("reward/")})
    print("  wind", np.round(np.asarray(s.info["wind_vel"]), 2), "goal", np.round(np.asarray(s.info["goal"]), 1),
          "preserve", {k: float(v) for k, v in s.info[wg.PRESERVE].items()})


if __name__ == "__main__":
    run(0.0, calm=True)
    run(10.0)
    run(30.0)
    # domain randomisation builds
    env = wg.G1WindGoal()
    m, ax = wg.domain_randomize(env.mjx_model, jax.random.split(jax.random.PRNGKey(0), 4))
    print("DR ok: kp range", float(m.actuator_gainprm[:, 0, 0].min()), float(m.actuator_gainprm[:, 0, 0].max()))

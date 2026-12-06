"""Roll out a wind-goal checkpoint and report what ends the episodes (+ a video).

    python rl/diagnose.py <checkpoint_dir> [--level 0] [--episodes 64]
"""
import argparse
from pathlib import Path

import jax
import jax.numpy as jp
import mediapy as media
import ffmpeg_setup  # noqa: F401  (ffmpeg for videos on a clean machine)
import numpy as np
from brax.training import networks as brax_networks
from brax.training.agents.ppo import checkpoint as ppo_ckpt

import g1_wind_goal as wg

brax_networks.KERNEL_INITIALIZER.setdefault(None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--level", type=float, default=0.0)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--stochastic", action="store_true", help="sample actions as in training")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    ckpt = Path(a.ckpt).resolve()
    cfg = wg.default_config()
    cfg.wind.fixed_level = max(a.level, 1e-3)
    cfg.wind.calm_prob = 1.0 if a.level == 0 else 0.0
    env = wg.G1WindGoal(config=cfg)
    policy = ppo_ckpt.load_policy(ckpt, deterministic=not a.stochastic)
    m = env.mj_model
    sadr = lambda n: m.sensor_adr[m.sensor(n).id]  # noqa: E731
    self_c = [sadr(n) for n in ("right_foot_left_foot_found", "left_foot_right_shin_found", "right_foot_left_shin_found")]

    def causes(s):
        d = s.data
        up = env.get_gravity(d, "torso")[-1]
        return jp.array([d.qpos[2] < cfg.fall_height, up < 0.5, jp.any(d.sensordata[jp.array(self_c)] > 0),
                         s.info["xcom"] < cfg.xcom_term, up < 0.0])

    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(lambda s, k: env.step(s, policy(s.obs, k)[0])))
    cz = jax.jit(jax.vmap(causes))
    s = reset(jax.random.split(jax.random.PRNGKey(0), a.episodes))
    s.info["wind_u"] = jp.ones(a.episodes)
    alive = np.ones(a.episodes, bool)
    end_t = np.full(a.episodes, np.nan)
    cause = np.zeros((a.episodes, 5), bool)
    traj, vx = [], []
    d0 = np.asarray(s.info["prev_dist"]).copy()
    dmin = d0.copy()
    key = jax.random.PRNGKey(1)
    for t in range(a.steps):
        key, k = jax.random.split(key)
        s = step(s, jax.random.split(k, a.episodes))
        c = np.asarray(cz(s))
        dn = np.asarray(s.done) > 0
        newly = dn & alive
        cause[newly] = c[newly]
        end_t[newly] = (t + 1) * env.dt
        dmin = np.where(alive, np.minimum(dmin, np.asarray(s.info["prev_dist"])), dmin)
        alive &= ~dn
        if alive[0]:
            traj.append(jax.tree.map(lambda x: x[0], s))
        vx.append(np.asarray(jax.vmap(lambda d: env.get_local_linvel(d, "pelvis"))(s.data))[alive, 0].mean()
                  if alive.any() else np.nan)
        if not alive.any():
            break
    names = ["pelvis<0.45", "tilt>60", "self-contact", "xcom<-0.8", "upside-down"]
    ended = ~np.isnan(end_t)
    print(f"level {a.level}: {ended.sum()}/{a.episodes} ended within {a.steps * env.dt:.0f} s; median end "
          f"{np.nanmedian(end_t):.2f} s")
    for i, n in enumerate(names):
        print(f"  {n:14s} {cause[ended, i].sum():3d}")
    only = cause[ended]
    print("  first-cause combos:", {str(tuple(np.array(names)[r])): int((only == r).all(1).sum())
                                    for r in np.unique(only, axis=0)})
    print("  mean forward speed while alive:", np.nanmean(vx[:100]))
    print(f"  goal distance: start median {np.median(d0):.1f} m, closed median {np.median(d0 - dmin):.1f} m, "
          f"reached (<0.3 m) {(dmin < 0.3).sum()}/{a.episodes}")
    if a.no_video:
        return
    out = ckpt.parent.parent / f"diagnose_{ckpt.name}_L{a.level:g}.mp4"
    frames = env.render(traj[::2], height=360, width=640, camera="track")
    media.write_video(out, frames, fps=1 / env.dt / 2)
    print("video:", out, len(traj), "steps")


if __name__ == "__main__":
    main()

"""Play a wind-goal checkpoint: gait statistics and a video with the goal and the wind drawn in.

    python rl/play.py <checkpoint_dir> --level 10 [--episodes 8] [--seconds 40] [--out DIR]

Runs N episodes (CPU is fine: JAX_PLATFORMS=cpu), reports per episode: outcome, time, distance closed,
touchdowns per second (contact phases >= 60 ms only), short contact / air phases (< 60 ms, foot chatter),
and renders the longest-lasting episode with the tracking camera, a red goal marker, a green start marker
and a blue arrow showing the wind (length proportional to speed).
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import mediapy as media
import ffmpeg_setup  # noqa: F401  (ffmpeg for videos on a clean machine)
import mujoco
import numpy as np
from brax.training import networks as brax_networks
from brax.training.agents.ppo import checkpoint as ppo_ckpt

import g1_wind_goal as wg

brax_networks.KERNEL_INITIALIZER.setdefault(None, None)


def phases(c, dt):
    edges = np.flatnonzero(np.diff(c.astype(int))) + 1
    runs = np.split(c, edges)[1:-1]
    return [(bool(r[0]), len(r) * dt) for r in runs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--level", type=float, default=10.0)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--gusts", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ckpt = Path(a.ckpt).resolve()
    cfg = wg.default_config()
    cfg.wind.fixed_level = max(a.level, 1e-3)
    cfg.wind.calm_prob = 1.0 if a.level == 0 else 0.0
    cfg.wind.gust_level = 0.0 if a.gusts else 1e9
    cfg.wind.gust_prob = 1.0
    env = wg.G1WindGoal(config=cfg)
    policy = ppo_ckpt.load_policy(ckpt, deterministic=True)
    m = env.mj_model
    sens = [m.sensor_adr[m.sensor(f"{g}_floor_found").id] for g in ("left_foot", "right_foot")]
    n, steps = a.episodes, int(a.seconds / env.dt)

    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(lambda s, k: env.step(s, policy(s.obs, k)[0])))
    s = reset(jax.random.split(jax.random.PRNGKey(7), n))
    s.info["wind_u"] = jp.ones(n)                       # mean wind = level
    goal = np.asarray(s.info["goal"] + s.info["home"])
    home = np.asarray(s.info["home"])
    wdir = np.asarray(s.info["wind_dir"])
    alive = np.ones(n, bool)
    outcome = np.array(["running"] * n, dtype=object)
    t_end = np.full(n, a.seconds)
    Q, C, W, D = [], [], [], []
    key = jax.random.PRNGKey(1)
    for t in range(steps):
        key, k = jax.random.split(key)
        prev = s
        s = step(s, jax.random.split(k, n))
        Q.append(np.asarray(prev.data.qpos))
        C.append(np.asarray(s.data.sensordata[:, jp.array(sens)]) > 0)
        W.append(np.asarray(s.info["wind_vel"]))
        D.append(np.asarray(s.info["prev_dist"]))
        dn = np.asarray(s.done) > 0
        succ = np.asarray(s.metrics["success"]) > 0
        for i in np.flatnonzero(dn & alive):
            outcome[i] = "reached" if succ[i] else "fell"
            t_end[i] = (t + 1) * env.dt
        alive &= ~dn
        if not alive.any():
            break
    Q, C, W, D = map(np.array, (Q, C, W, D))
    res = []
    for i in range(n):
        T = int(round(t_end[i] / env.dt))
        c = C[:T, i]
        ph = [p for f in range(2) for p in phases(c[:, f], env.dt)]
        long_stance = sum(1 for f in range(2) for on, d in phases(c[:, f], env.dt) if on and d >= 0.06)
        res.append(dict(outcome=outcome[i], seconds=round(float(t_end[i]), 2),
                        start_dist=round(float(D[0, i]), 1), closed=round(float(D[0, i] - D[:T, i].min()), 1),
                        touchdowns_per_s=round(long_stance / max(t_end[i], 1e-6), 2),
                        short_phase_share=round(sum(d < 0.06 for _, d in ph) / max(len(ph), 1), 3),
                        mean_wind=round(float(np.linalg.norm(W[:T, i, :2], axis=1).mean()), 1)))
        print(i, res[-1])
    best = int(np.argmax([r["seconds"] + (100 if r["outcome"] == "reached" else 0) for r in res]))
    out = Path(a.out) if a.out else ckpt.parent.parent / "videos"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{ckpt.name}_wind{a.level:g}{'_gusts' if a.gusts else ''}"
    (out / f"play_{tag}.json").write_text(json.dumps(dict(level=a.level, gusts=a.gusts, episodes=res), indent=1))

    # render the chosen episode
    T = int(round(t_end[best] / env.dt))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 480, 854)
    frames = []
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 4.5, -20
    for t in range(0, T, 2):
        d.qpos[:] = Q[t, best]
        mujoco.mj_forward(m, d)
        cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.6]
        cam.azimuth = 90 + np.degrees(np.arctan2(goal[best, 1] - home[best, 1], goal[best, 0] - home[best, 0])) + 60
        r.update_scene(d, cam)
        sc = r.scene

        def add(gtype, size, pos, rgba, mat=np.eye(3)):
            if sc.ngeom >= sc.maxgeom:
                return
            g = sc.geoms[sc.ngeom]
            mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float), mat.ravel(),
                                np.asarray(rgba, np.float32))
            sc.ngeom += 1
        add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.3, 0.005, 0], [goal[best, 0], goal[best, 1], 0.005], [1, 0.1, 0.1, 0.8])
        add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.03, 0.6, 0], [goal[best, 0], goal[best, 1], 0.6], [1, 0.1, 0.1, 0.8])
        add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.25, 0.005, 0], [home[best, 0], home[best, 1], 0.005], [0.1, 0.8, 0.2, 0.6])
        wv = W[t, best]
        sp = np.linalg.norm(wv[:2])
        if sp > 0.1:
            fr = np.zeros(6)
            p0 = np.array([d.qpos[0], d.qpos[1], 1.5]) - wv / sp * (0.6 + 0.04 * sp)
            g = sc.geoms[sc.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                np.array([0.2, 0.4, 1.0, 0.9], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, p0, p0 + wv / sp * (0.6 + 0.04 * sp) * 0.9)
            sc.ngeom += 1
            del fr
        frames.append(r.render())
    f = out / f"play_{tag}.mp4"
    media.write_video(f, frames, fps=1 / env.dt / 2)
    print("rendered episode", best, res[best], "->", f)


if __name__ == "__main__":
    main()

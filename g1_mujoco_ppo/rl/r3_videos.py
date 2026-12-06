"""Presentation videos of a wind-goal PPO checkpoint (MJX), 15-20 s each, wind arrow and captions.

    python rl/r3_videos.py <checkpoint_dir> --out <dir>

Constant straight command 0.6 m/s (unassisted), nominal model, shielded drag, uniform wind:
  ppo_calm.mp4            no wind
  ppo_side15.mp4          15 m/s steady from the left (2 s ramp)
  ppo_head20.mp4          20 m/s steady headwind (3 s ramp)
  ppo_gusts17.mp4         17 m/s mean from the left with Dryden gusts
  ppo_fall_limit.mp4      headwind rising from 20 m/s by 0.5 m/s every 3 s until the fall (last 18 s shown)
"""
import argparse
from pathlib import Path

import jax
import jax.numpy as jp
import mediapy as media
import ffmpeg_setup  # noqa: F401  (ffmpeg for videos on a clean machine)
import mujoco
import numpy as np
from brax.training import networks as brax_networks
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from PIL import Image, ImageDraw, ImageFont

import contract_eval as ce
import g1_wind_goal as wg

brax_networks.KERNEL_INITIALIZER.setdefault(None, None)
W, H = 854, 480
# name, wind-from deg, gusts, mean(t) function, seconds, title
CASES = [
    ("ppo_calm", 0, False, lambda t: 0.0, 18.0, "PPO-final, calm air"),
    ("ppo_side15", 90, False, lambda t: 15.0 * min(1.0, max(0.0, (t - 1.0) / 2.0)), 18.0,
     "PPO-final, 15 m/s steady wind from the left"),
    ("ppo_head20", 0, False, lambda t: 20.0 * min(1.0, max(0.0, (t - 1.0) / 3.0)), 18.0,
     "PPO-final, 20 m/s steady headwind"),
    ("ppo_gusts17", 90, True, lambda t: 17.0 * min(1.0, max(0.0, (t - 1.0) / 2.0)), 18.0,
     "PPO-final, 17 m/s mean wind from the left with Dryden gusts"),
    ("ppo_fall_limit", 0, False, lambda t: min(20.0, 20.0 * max(0.0, (t - 1.0) / 3.0)) if t < 7 else
     20.0 + 0.5 * np.floor((t - 7.0) / 3.0), 90.0, "PPO-final at its limit: headwind rising 0.5 m/s every 3 s"),
]


def font(size, bold=False):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def caption(frame, top, bottom):
    im = Image.fromarray(frame).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rectangle([0, 0, W, 34], fill=(11, 11, 11, 170))
    d.text((12, 8), top, font=font(17, True), fill=(255, 255, 255, 255))
    d.rectangle([0, H - 32, W, H], fill=(11, 11, 11, 170))
    d.text((12, H - 25), bottom, font=font(15), fill=(240, 240, 240, 255))
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--speed", type=float, default=0.6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = wg.default_config()
    cfg.wind.fixed_level = 1.0
    cfg.wind.gust_level = 0.0
    cfg.wind.gust_prob = 0.5
    cfg.latency_prob = 0.0
    cfg.task.stand_prob = 0.0
    env = ce.EvalEnv(config=cfg)
    m = env.mj_model
    policy = ppo_ckpt.load_policy(Path(a.ckpt).resolve(), deterministic=True)
    n = len(CASES)
    s = jax.jit(jax.vmap(env.reset))(jp.stack([jax.random.PRNGKey(1000)] * n))
    yaw0 = np.asarray(s.info["yaw0"])
    wdir = np.stack([-np.array([np.cos(y + np.radians(c[1])), np.sin(y + np.radians(c[1])), 0.0])
                     for y, c in zip(yaw0, CASES)])
    fixed = dict(wind_dir=jp.array(wdir), calm=jp.zeros(n, bool), cd_scale=jp.ones(n), log_profile=jp.zeros(n, bool),
                 latency=jp.zeros(n, bool), stand=jp.zeros(n, bool),
                 gust_u=jp.array([0.0 if c[2] else 1.0 for c in CASES]),
                 cmd_fixed=jp.tile(jp.array([a.speed, 0, 0.0]), (n, 1)),
                 goal=jp.array(1000.0 * np.stack([np.cos(yaw0), np.sin(yaw0)], 1)))
    s.info.update(fixed)
    pelvis = m.body("pelvis").id

    @jax.jit
    def step(s, k, u):
        s.info["wind_u"] = u
        act = jax.vmap(lambda o, kk: policy(o, kk)[0])(s.obs, jax.random.split(k, n))
        s = jax.vmap(env.step)(s, act)
        s.info.update(fixed)
        return s

    dt = env.dt
    T = int(max(c[4] for c in CASES) / dt)
    Q, Wv, M = [], [], []
    fell = np.full(n, -1)
    key = jax.random.PRNGKey(3)
    for i in range(T):
        t = i * dt
        u = jp.array([c[3](t) for c in CASES])
        key, k = jax.random.split(key)
        s = step(s, k, u)
        Q.append(np.asarray(s.data.qpos))
        Wv.append(np.asarray(s.info["wind_vel"]))
        M.append(np.asarray(u))
        up = np.asarray(s.data.xmat[:, pelvis, 2, 2])
        z = np.asarray(s.data.qpos[:, 2])
        for j in np.flatnonzero((fell < 0) & ((z < 0.45) | (up < 0.5))):
            fell[j] = i
        if fell[-1] >= 0 and i > fell[-1] + int(2.5 / dt):
            break
    Q, Wv, M = map(np.array, (Q, Wv, M))
    r = mujoco.Renderer(m, H, W)
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    for j, (name, ang, gusts, _, secs, title) in enumerate(CASES):
        if name == "ppo_fall_limit":
            end = (fell[j] + int(0.8 / dt)) if fell[j] >= 0 else len(Q)   # floor collides with feet only
            start = max(0, end - int(18.0 / dt))
        else:
            start, end = 0, min(len(Q), int(secs / dt))
            if fell[j] >= 0:
                end = min(end, fell[j] + int(0.8 / dt))
        frames = []
        for i in range(start, end, 2):
            q = Q[i, j]
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            yaw = np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))
            cam.lookat[:] = [q[0], q[1], 0.6]
            # camera perpendicular to the wind (arrow and lean visible); robot side view in calm air
            wd = wdir[j] if ang is not None and CASES[j][3](10.0) > 0 else np.array([np.cos(yaw), np.sin(yaw), 0])
            cam.distance, cam.elevation = 3.4, -12
            cam.azimuth = np.degrees(np.arctan2(wd[1], wd[0])) + 90
            r.update_scene(d, cam)
            sc = r.scene
            wv = Wv[i, j]
            sp = np.linalg.norm(wv[:2])
            if sp > 0.1 and sc.ngeom < sc.maxgeom:
                uu = wv / sp
                g = sc.geoms[sc.ngeom]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                    np.array([0.2, 0.4, 1.0, 0.95], np.float32))
                p0 = np.array([q[0], q[1], 1.35]) - uu * 1.0
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.04, p0, p0 + uu * (0.25 + 0.035 * sp))
                sc.ngeom += 1
            t = i * dt
            if fell[j] >= 0 and i >= fell[j]:
                bottom = f"Fell at {M[fell[j], j]:.1f} m/s mean wind (blue arrow = wind)"
            else:
                bottom = (f"Wind {M[i, j]:.1f} m/s mean" + (f", {sp:.1f} m/s now" if gusts else "") +
                          f"  |  t = {t:4.1f} s  |  blue arrow = wind  |  command 0.6 m/s straight, no helpers")
            frames.append(caption(r.render(), title, bottom))
        media.write_video(out / f"{name}.mp4", frames, fps=25)
        print(name, f"{len(frames) / 25:.1f} s", "fell at", None if fell[j] < 0 else round(float(M[fell[j], j]), 1),
              flush=True)
    r.close()


if __name__ == "__main__":
    main()

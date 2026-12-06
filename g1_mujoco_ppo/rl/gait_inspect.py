"""Gait inspection videos and numbers for a wind-goal checkpoint.

    python rl/gait_inspect.py <checkpoint_dir> --out <new_dir>

Runs the deterministic policy with a constant straight command (unassisted, as in the contract evaluation) in four
conditions: calm; steady headwind 10 m/s; steady headwind 15 m/s; steady wind from the left 15 m/s (uniform,
nominal model, wind switched on after 2 s). For each it writes
  <case>.mp4         side view | front view, a foot-contact strip, real time, then the last 3 s at 1/4 speed
  <case>_gait.png    foot heights and contacts over time
  gait_stats.json    cadence, stance / swing durations, short (<60 ms) contacts, step length, speed, lean
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import matplotlib
import mujoco
import numpy as np
from brax.training import networks as brax_networks
from brax.training.agents.ppo import checkpoint as ppo_ckpt
from PIL import Image, ImageDraw, ImageFont

import contract_eval as ce
import g1_wind_goal as wg

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mediapy as media  # noqa: E402
import ffmpeg_setup  # noqa: E402,F401

brax_networks.KERNEL_INITIALIZER.setdefault(None, None)
CASES = [("calm", 0.0, 0), ("headwind_10", 10.0, 0), ("headwind_15", 15.0, 0), ("left_15", 15.0, 90)]
FPS = 25


def runs(c):
    edges = np.flatnonzero(np.diff(c.astype(int))) + 1
    return [(bool(r[0]), len(r)) for r in np.split(c, edges)[1:-1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=14.0)
    ap.add_argument("--speed", type=float, default=0.6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = wg.default_config()
    cfg.wind.fixed_level = 1.0
    cfg.wind.gust_level = 1e9
    cfg.latency_prob = 0.0
    cfg.task.stand_prob = 0.0
    env = ce.EvalEnv(config=cfg)
    m = env.mj_model
    policy = ppo_ckpt.load_policy(Path(a.ckpt).resolve(), deterministic=True)
    n = len(CASES)
    s = jax.jit(jax.vmap(env.reset))(jp.stack([jax.random.PRNGKey(1000)] * n))
    yaw0 = np.asarray(s.info["yaw0"])
    wdir = np.stack([-np.array([np.cos(y + np.radians(d)), np.sin(y + np.radians(d)), 0.0])
                     for y, (_, _, d) in zip(yaw0, CASES)])
    fixed = dict(wind_dir=jp.array(wdir), calm=jp.zeros(n, bool), cd_scale=jp.ones(n), log_profile=jp.zeros(n, bool),
                 latency=jp.zeros(n, bool), stand=jp.zeros(n, bool), gust_u=jp.ones(n),
                 cmd_fixed=jp.tile(jp.array([a.speed, 0, 0.0]), (n, 1)),
                 goal=jp.array(1000.0 * np.stack([np.cos(yaw0), np.sin(yaw0)], 1)))
    s.info.update(fixed)
    floor = [m.sensor_adr[m.sensor(f"{f}_foot_floor_found").id] for f in ("left", "right")]

    @jax.jit
    def step(s, k, u):
        s.info["wind_u"] = u
        act = jax.vmap(lambda o, kk: policy(o, kk)[0])(s.obs, jax.random.split(k, n))
        s = jax.vmap(env.step)(s, act)
        s.info.update(fixed)
        return s

    T = int(a.seconds / env.dt)
    Q, C, FZ, W = [], [], [], []
    key = jax.random.PRNGKey(2)
    for i in range(T):
        t = i * env.dt
        u = jp.array([sp * min(1.0, max(0.0, (t - 2.0) / 2.0)) for _, sp, _ in CASES])
        key, k = jax.random.split(key)
        s = step(s, k, u)
        Q.append(np.asarray(s.data.qpos))
        C.append(np.asarray(s.data.sensordata[:, jp.array(floor)]) > 0)
        FZ.append(np.asarray(s.data.site_xpos[:, env._feet_site_id, 2]))
        W.append(np.asarray(s.info["wind_vel"]))
    Q, C, FZ, W = map(np.array, (Q, C, FZ, W))
    dt = env.dt
    t = np.arange(T) * dt

    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 360, 480)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    font = ImageFont.load_default()
    stats = {}
    for ci, (name, sp, ang) in enumerate(CASES):
        q, c, fz = Q[:, ci], C[:, ci], FZ[:, ci]
        fell = np.flatnonzero(q[:, 2] < 0.45)
        end = fell[0] if len(fell) else T
        sl = slice(int(4.0 / dt), end)                      # after the wind ramp
        ph = [p for f in range(2) for p in runs(c[sl, f])]
        stance = [k_ * dt for on, k_ in ph if on]
        swing = [k_ * dt for on, k_ in ph if not on]
        short = sum(k_ * dt < 0.06 for _, k_ in ph)
        td = sum(int(np.sum(np.diff(c[sl, f].astype(int)) == 1)) for f in range(2))
        dur = (end - int(4.0 / dt)) * dt
        yaw = np.arctan2(2 * (q[:, 3] * q[:, 6] + q[:, 4] * q[:, 5]), 1 - 2 * (q[:, 5] ** 2 + q[:, 6] ** 2))
        R = np.stack([np.cos(yaw), np.sin(yaw)], 1)
        v = np.gradient(q[:, :2], axis=0) / dt
        fwd = (v * R).sum(1)
        w_, x_, y_, z_ = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
        pitch = np.degrees(np.arcsin(np.clip(2 * (w_ * y_ - z_ * x_), -1, 1)))
        roll = np.degrees(np.arctan2(2 * (w_ * x_ + y_ * z_), 1 - 2 * (x_ ** 2 + y_ ** 2)))
        clean_td = sum(1 for f in range(2) for on, k_ in runs(c[sl, f]) if on and k_ * dt >= 0.06)
        stats[name] = dict(wind_ms=sp, wind_from_deg=ang, fell_at_s=float(t[end]) if end < T else None,
                           seconds_analysed=round(dur, 1), touchdowns_per_s=round(td / dur, 2),
                           clean_touchdowns_per_s=round(clean_td / dur, 2),
                           short_contacts_pct=round(100 * short / max(len(ph), 1), 1),
                           median_stance_s=round(float(np.median(stance)), 3) if stance else None,
                           median_swing_s=round(float(np.median(swing)), 3) if swing else None,
                           double_support_pct=round(100 * float(np.mean(c[sl].all(1))), 1),
                           flight_pct=round(100 * float(np.mean(~c[sl].any(1))), 1),
                           mean_forward_speed=round(float(fwd[sl].mean()), 3),
                           step_length_m=round(float(fwd[sl].mean() / max(td / dur, 1e-6)), 3),
                           pelvis_pitch_deg=round(float(pitch[sl].mean()), 1), pelvis_roll_deg=round(float(roll[sl].mean()), 1),
                           max_foot_lift_m=round(float((fz[sl] - fz[sl].min(0)).max()), 3))
        # gait plot (last 4 s)
        fig, ax = plt.subplots(2, 1, figsize=(10, 4), sharex=True, constrained_layout=True)
        w0 = max(int(4.0 / dt), end - int(4.0 / dt))
        tt = t[w0:end]
        for f, (lab, col) in enumerate((("left", "#2a78d6"), ("right", "#eb6834"))):
            ax[0].plot(tt, fz[w0:end, f] - fz[sl, f].min(), color=col, lw=2, label=f"{lab} foot")
            ax[1].fill_between(tt, f + 0.1, f + 0.9, where=c[w0:end, f], color=col, step="mid")
        ax[0].set_ylabel("foot height (m)")
        ax[0].legend(loc="upper right", frameon=False)
        ax[1].set_yticks([0.5, 1.5], ["left", "right"])
        ax[1].set_ylabel("contact")
        ax[1].set_xlabel("time (s)")
        ax[0].set_title(f"{name}: {stats[name]['clean_touchdowns_per_s']} touchdowns/s, stance "
                        f"{stats[name]['median_stance_s']} s, swing {stats[name]['median_swing_s']} s, "
                        f"{stats[name]['short_contacts_pct']}% contacts < 60 ms", loc="left", fontsize=10)
        fig.savefig(out / f"{name}_gait.png", dpi=120)
        plt.close(fig)
        # video: side | front + contact strip
        frames = []
        idx = list(range(0, end, 2)) + [j for j in range(max(0, end - int(3 / dt)), end) for _ in range(2)]
        slow_from = len(range(0, end, 2))
        hist = []
        for fi, j in enumerate(idx):
            d.qpos[:] = q[j]
            mujoco.mj_forward(m, d)
            views = []
            for az in (np.degrees(yaw[j]) + 90, np.degrees(yaw[j]) + 180):
                cam.lookat[:] = [q[j, 0], q[j, 1], 0.55]
                cam.distance, cam.elevation, cam.azimuth = 2.6, -8, az
                r.update_scene(d, cam)
                sc = r.scene
                wv = W[j, ci]
                spd = np.linalg.norm(wv[:2])
                if spd > 0.1 and sc.ngeom < sc.maxgeom:
                    uu = wv / spd
                    g = sc.geoms[sc.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                        np.array([0.2, 0.4, 1.0, 0.9], np.float32))
                    p0 = np.array([q[j, 0], q[j, 1], 1.35]) - uu * 0.9
                    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, p0, p0 + uu * (0.2 + 0.03 * spd))
                    sc.ngeom += 1
                views.append(r.render())
            img = Image.fromarray(np.hstack(views))
            canvas = Image.new("RGB", (960, 360 + 70), (252, 252, 251))
            canvas.paste(img, (0, 0))
            dr = ImageDraw.Draw(canvas)
            hist.append(c[j])
            hist = hist[-200:]
            for f, col in ((0, (42, 120, 214)), (1, (235, 104, 52))):
                y0 = 368 + f * 22
                dr.text((6, y0 + 4), "L" if f == 0 else "R", fill=(30, 30, 30), font=font)
                for k_, cc in enumerate(hist):
                    if cc[f]:
                        x = 24 + k_ * 4.6
                        dr.rectangle([x, y0, x + 4.6, y0 + 16], fill=col)
            label = (f"{name.replace('_', ' ')} | wind {np.linalg.norm(W[j, ci][:2]):4.1f} m/s | t {t[j]:5.2f} s | "
                     f"{'1/4 speed' if fi >= slow_from else 'real time'} | side view | front view")
            dr.text((8, 412), label, fill=(30, 30, 30), font=font)
            frames.append(np.array(canvas))
        media.write_video(out / f"{name}.mp4", frames, fps=FPS)
        print(name, stats[name], flush=True)
    r.close()
    (out / "gait_stats.json").write_text(json.dumps(stats, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()

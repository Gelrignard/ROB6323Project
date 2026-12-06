"""Baseline experiments video: Unitree's pretrained G1 policy (no training) in the suite's main wind cases.

    python report/make_baseline_video.py
        -> report/G1_baseline_experiments_video.mp4 (all cases, with title and summary cards)
        -> runs_rl_videos/baseline/<case>.mp4      (one clip per case)

Same robot and drag as the baseline suite (29-joint G1, arms down, training-model torque limits, shielded and
calibrated per-part drag) and the suite's wind schedule: 0.5 m/s steps with a 1 s ramp, each held 8 s (20 s with
gusts, one lap on circles). To keep clips short the wind starts about 1.5 m/s below the case's suite fall speed, and
clips play at 2x speed. Each clip ends 3 s after the fall; the caption compares it with the suite's mean +- SD.
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "report"))
from make_video import FPS, H, W, caption, card  # noqa: E402

CLIPS = ROOT / "runs_rl_videos" / "baseline"
OUT = ROOT / "report" / "G1_baseline_experiments_video.mp4"
SUITE = pd.read_csv(ROOT / "runs" / "suite_v4" / "tables" / "falls_table.csv")
SUITE = SUITE[(SUITE.arms.fillna("down") == "down") & (SUITE.model.fillna("29dof") == "29dof")]

# name, title, kind, condition, wind-from angle (deg, relative to heading) or None, turn, waist (deg)
CASES = [
    ("walk_headwind", "Walking 0.5 m/s, headwind", "walk", "uniform", 0, 0.0, 0),
    ("walk_left", "Walking, wind from the left (the weak side)", "walk", "uniform", 90, 0.0, 0),
    ("walk_right", "Walking, wind from the right", "walk", "uniform", -90, 0.0, 0),
    ("walk_tailwind", "Walking, tailwind", "walk", "uniform", 180, 0.0, 0),
    ("walk_headwind_gusts", "Walking, headwind with Dryden gusts", "walk", "dryden", 0, 0.0, 0),
    ("walk_headwind_lean20", "Walking, headwind, torso leaned 20 deg forward", "walk", "uniform", 0, 0.0, 20),
    ("step_in_place_headwind", "Stepping in place (zero speed command), headwind", "stand", "uniform", 0, 0.0, 0),
    ("circle_clockwise", "Walking a 1 m circle clockwise (wind fixed in the world)", "circle", "uniform", None, -0.5, 0),
]


def suite_row(kind, cond, angle, turn, waist):
    t = SUITE[(SUITE.kind == kind) & (SUITE.condition == cond) & (SUITE.waist_deg.fillna(0) == waist)]
    t = t[t.angle == angle] if angle is not None else t[t.turn == turn]
    r = t.iloc[0]
    return float(r["mean"]), float(r["sd"])


def clip(name, title, kind, cond, angle, turn, waist):
    """One case on the suite's own schedule (wind_suite.run_case): 0.5 m/s levels with a 1 s ramp, each held 8 s
    (20 s with gusts, one full lap on circles), starting about 1.5 m/s (gusts: 1 m/s) below the suite's mean fall
    speed. Rendered at 12.5 Hz and played at 25 fps (2x speed)."""
    import shield
    from circle_unitree import UnitreeG1
    from wind_field import WindField
    from wind_suite import CONDITIONS, WIND_TOWARD_DEG, quat_yaw, wrap, yaw_of
    mean_fall, sd_fall = suite_row(kind, cond, angle, turn, waist)
    first = max(0.5, np.floor((mean_fall - (1.0 if cond == "dryden" else 1.5)) / 0.5) * 0.5)
    hold = 20.0 if cond == "dryden" else 8.0
    turning = kind == "circle"
    speed = 0.0 if kind == "stand" else 0.5
    g = UnitreeG1(speed, turn, "29dof", "down", np.radians(waist), "training")
    m, d = g.m, g.d
    w = WindField(m, WIND_TOWARD_DEG, rng=np.random.default_rng(0),
                  shield=shield.get("down", float(waist), model="29dof"), **CONDITIONS[cond])
    wind_from = np.radians(WIND_TOWARD_DEG + 180)
    yt = 0.0 if turning else wrap(wind_from - np.radians(angle))
    d.qpos[3:7] = quat_yaw(yt)
    mujoco.mj_forward(m, d)
    cs = np.array(g.cfg["cmd_scale"], dtype=np.float32)
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = (3.4, -14) if not turning else (4.4, -22)
    spf = int(round(2 / FPS / m.opt.timestep))          # 2x speed
    st = dict(phase="settle", t0=0.0, prev=0.0, level=0.0, mean=0.0, turned=0.0, last_yaw=yt)
    frames, fell_at, wind_at_fall, k = [], None, None, 0
    while d.time < 240:
        t = d.time
        yaw = yaw_of(d.qpos[3:7])
        if st["phase"] == "settle" and t >= 2.0:
            st.update(phase="ramp", t0=t, prev=0.0, level=first)
        if st["phase"] == "ramp":
            dur = 2.0 if st["prev"] == 0.0 else 1.0
            a = min(1.0, (t - st["t0"]) / dur)
            st["mean"] = st["prev"] + a * (st["level"] - st["prev"])
            if a >= 1.0:
                st.update(phase="hold", t0=t, turned=0.0, last_yaw=yaw)
        elif st["phase"] == "hold":
            if turning:
                st["turned"] += wrap(yaw - st["last_yaw"])
                st["last_yaw"] = yaw
                done = abs(st["turned"]) >= 2 * np.pi
            else:
                done = t - st["t0"] >= hold
            if done:
                st.update(phase="ramp", t0=t, prev=st["mean"], level=st["level"] + 0.5)
        w.mean = st["mean"]
        g.cmd = (np.array([0.5, 0, turn], np.float32) if turning else
                 np.array([speed, 0, np.clip(1.5 * wrap(yt - yaw), -0.8, 0.8)], np.float32)) * cs
        for _ in range(g.decim):
            w.step_gusts(g.dt)
            w.apply(d)
            g.step()
            k += 1
            if k % spf:
                continue
            cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.55]
            cam.azimuth = (np.degrees(yt) + 180 - 35) if not turning else 225.0
            r.update_scene(d, cam)
            sc = r.scene
            v = w.vel_ref
            sp = np.linalg.norm(v[:2])
            if sp > 0.1 and sc.ngeom < sc.maxgeom:
                u = v / sp
                gm = sc.geoms[sc.ngeom]
                mujoco.mjv_initGeom(gm, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                    np.array([0.2, 0.4, 1.0, 0.9], np.float32))
                p0 = np.array([d.qpos[0], d.qpos[1], 1.25]) - u * 1.1
                mujoco.mjv_connector(gm, mujoco.mjtGeom.mjGEOM_ARROW, 0.035, p0, p0 + u * (0.25 + 0.03 * sp))
                sc.ngeom += 1
            per = "per lap" if turning else f"{hold:.0f} s per step"
            bottom = (f"Mean wind {w.mean:.1f} m/s" + (f" (now {sp:.1f} with gusts)" if cond == "dryden" else "")
                      + f";  +0.5 m/s steps, {per};  2x speed")
            if fell_at is not None:
                bottom = (f"Fell at {wind_at_fall:.1f} m/s mean wind.  Baseline suite: {mean_fall:.1f} +- "
                          f"{sd_fall:.1f} m/s (5 seeds)")
            frames.append(caption(r.render(), "Baseline, no training: " + title, bottom))
        if fell_at is None and g.fallen():
            fell_at, wind_at_fall = d.time, st["mean"]
        if fell_at is not None and d.time > fell_at + 3.0:
            break
    r.close()
    print(f"{name}: fell at {wind_at_fall} m/s (suite {mean_fall:.1f} +- {sd_fall:.1f}), {len(frames) / FPS:.0f} s",
          flush=True)
    CLIPS.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(CLIPS / f"{name}.mp4", frames, fps=FPS, codec="libx264", quality=8, macro_block_size=1)
    return frames, dict(name=title, fell=wind_at_fall, suite=mean_fall, sd=sd_fall)


def main():
    ink, ink2, acc = (11, 11, 11), (82, 81, 78), (28, 92, 171)
    frames = card([("Baseline wind experiments", 38, True, ink),
                   ("Unitree G1, pretrained walking policy, no training", 22, False, ink2),
                   ("", 10, False, ink),
                   ("29-joint G1, arms down, Unitree's training-model torque limits.", 17, False, ink),
                   ("Drag on all 36 body parts, corrected for shielding, Cd 1.15.", 17, False, ink),
                   ("Each clip: the wind rises until the robot falls.", 17, False, ink),
                   ("", 10, False, ink),
                   ("Same wind schedule as the suite: +0.5 m/s steps held 8 s (gusts 20 s, circles 1 lap),", 15,
                    False, acc),
                   ("starting about 1.5 m/s below the measured fall speed. Played at 2x speed.", 15, False, acc)], 6)
    results = []
    for c in CASES:
        f, res = clip(*c)
        frames += f
        results.append(res)
    lines = [("Fall wind speed: this video vs. the baseline suite", 26, True, ink), ("", 8, False, ink)]
    for x in results:
        lines.append((x['name'], 14, False, ink2))
        lines.append((f"      video {x['fell']:.1f} m/s   |   suite {x['suite']:.1f} +- {x['sd']:.1f} m/s", 14, True,
                      ink))
    frames += card(lines, 8)
    imageio.mimwrite(OUT, frames, fps=FPS, codec="libx264", quality=8, macro_block_size=1)
    print(f"{len(frames) / FPS:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()

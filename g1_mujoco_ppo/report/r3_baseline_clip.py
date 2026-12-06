"""Baseline contrast clip: Unitree's pretrained policy (no training) walking with 12 m/s steady wind from the left.

    python report/r3_baseline_clip.py   -> round3_results/presentation/videos/baseline_left12_fall.mp4

Same robot and drag as the baseline suite (29-joint G1, arms down, training-model torque limits, shielded drag).
8 s calm walking, 4 s ramp to 12 m/s, then held until the fall; real time; the clip ends 2.5 s after the fall (max 25 s).
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "report"))
from make_video import FPS, H, W, caption  # noqa: E402

OUT = ROOT / "round3_results" / "presentation" / "videos"


def main():
    import shield
    from circle_unitree import UnitreeG1
    from wind_field import WindField
    from wind_suite import CONDITIONS, WIND_TOWARD_DEG, quat_yaw, wrap, yaw_of
    OUT.mkdir(parents=True, exist_ok=True)
    g = UnitreeG1(0.5, 0.0, "29dof", "down", 0.0, "training")
    m, d = g.m, g.d
    w = WindField(m, WIND_TOWARD_DEG, rng=np.random.default_rng(0), shield=shield.get("down", 0.0, model="29dof"),
                  **CONDITIONS["uniform"])
    yt = wrap(np.radians(WIND_TOWARD_DEG + 180) - np.radians(90))      # wind from the robot's left
    d.qpos[3:7] = quat_yaw(yt)
    mujoco.mj_forward(m, d)
    cs = np.array(g.cfg["cmd_scale"], dtype=np.float32)
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 3.3, -14
    spf = int(round(1 / FPS / m.opt.timestep))
    frames, fell_at, k = [], None, 0
    while d.time < 25.0:
        t = d.time
        w.mean = 0.0 if t < 8 else min(12.0, 12.0 * (t - 8.0) / 4.0)
        yaw = yaw_of(d.qpos[3:7])
        g.cmd = np.array([0.5, 0, np.clip(1.5 * wrap(yt - yaw), -0.8, 0.8)], np.float32) * cs
        for _ in range(g.decim):
            w.step_gusts(g.dt)
            w.apply(d)
            g.step()
            k += 1
            if k % spf:
                continue
            cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.6]
            cam.azimuth = np.degrees(yt) + 180 - 40
            r.update_scene(d, cam)
            sc = r.scene
            v = w.vel_ref
            sp = np.linalg.norm(v[:2])
            if sp > 0.1 and sc.ngeom < sc.maxgeom:
                u = v / sp
                gm = sc.geoms[sc.ngeom]
                mujoco.mjv_initGeom(gm, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                    np.array([0.2, 0.4, 1.0, 0.95], np.float32))
                p0 = np.array([d.qpos[0], d.qpos[1], 1.35]) - u * 1.0
                mujoco.mjv_connector(gm, mujoco.mjtGeom.mjGEOM_ARROW, 0.04, p0, p0 + u * (0.25 + 0.035 * sp))
                sc.ngeom += 1
            bottom = (f"Fell {fell_at:.1f} s after the wind reached 12 m/s" if fell_at is not None else
                      f"Wind {w.mean:4.1f} m/s steady from the left  |  t = {t:4.1f} s  |  blue arrow = wind")
            frames.append(caption(r.render(), "Baseline (no training): Unitree pretrained policy, wind from the left",
                                  bottom))
        if fell_at is None and g.fallen():
            fell_at = d.time - 12.0
        if fell_at is not None and d.time > fell_at + 12.0 + 2.5:
            break
    r.close()
    imageio.mimwrite(OUT / "baseline_left12_fall.mp4", frames, fps=FPS, codec="libx264", quality=8, macro_block_size=1)
    print(f"{len(frames) / FPS:.1f} s, fell {fell_at} s after reaching 12 m/s -> {OUT / 'baseline_left12_fall.mp4'}")


if __name__ == "__main__":
    main()

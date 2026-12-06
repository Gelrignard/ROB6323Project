"""Project video: the untrained baseline in rising wind, then the first wind-trained policy.

    python report/make_video.py        # -> report/G1_wind_project_video.mp4 (854x480, 25 fps)

1. Title card.
2. Baseline (no training): Unitree's pretrained policy on the 29-joint G1 (arms down, training-model torque
   limits, corrected per-part drag), walking at 0.5 m/s with steady wind from the left that rises 1 m/s every
   2.5 s from 8 m/s until it falls (the suite's weakest direction, fall at about 12 m/s).
3. Trained policy (v4 after 20M steps, Playground G1): walking to a goal at 10 m/s and at 15 m/s
   (clips from runs_rl_videos, rendered by rl/play.py).
4. Summary card with the measured numbers.
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
W, H, FPS = 854, 480, 25
FONT = "C:/Windows/Fonts/arial.ttf"
FONTB = "C:/Windows/Fonts/arialbd.ttf"
VID = ROOT / "runs_rl_videos" / "20261121-141429-stage1_v4_warm"
OUT = ROOT / "report" / "G1_wind_project_video.mp4"


def font(size, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, size)


def caption(frame, top, bottom=None):
    im = Image.fromarray(frame).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rectangle([0, 0, W, 34], fill=(11, 11, 11, 170))
    d.text((12, 7), top, font=font(17, True), fill=(255, 255, 255, 255))
    if bottom:
        d.rectangle([0, H - 32, W, H], fill=(11, 11, 11, 170))
        d.text((12, H - 26), bottom, font=font(15), fill=(240, 240, 240, 255))
    return np.array(Image.alpha_composite(im, ov).convert("RGB"))


def card(lines, seconds):
    im = Image.new("RGB", (W, H), (252, 252, 251))
    d = ImageDraw.Draw(im)
    y = 70
    for text, size, bold, color in lines:
        d.text((50, y), text, font=font(size, bold), fill=color)
        y += int(size * 1.55)
    return [np.array(im)] * int(seconds * FPS)


def baseline_clip():
    import shield
    from circle_unitree import UnitreeG1
    from wind_field import WindField
    from wind_suite import quat_yaw, wrap, yaw_of
    g = UnitreeG1(0.5, 0, "29dof", "down", 0.0, "training")
    m, d = g.m, g.d
    w = WindField(m, 90.0, "uniform", shield=shield.get("down", 0.0, model="29dof"))   # blows toward +y
    yt = wrap(np.radians(270) - np.radians(90))          # heading so the wind comes from the robot's left
    d.qpos[3:7] = quat_yaw(yt)
    mujoco.mj_forward(m, d)
    cs = np.array(g.cfg["cmd_scale"], dtype=np.float32)
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 3.2, -12
    frames, fell_at, wind_at_fall = [], None, None
    steps_per_frame = int(round(1 / FPS / m.opt.timestep))
    k = 0
    while True:
        t = d.time
        if t < 2.0:
            w.mean = 0.0
        elif t < 4.0:
            w.mean = 8.0 * (t - 2.0) / 2.0
        else:
            w.mean = 8.0 + np.floor((t - 4.0) / 2.5)
        yaw = yaw_of(d.qpos[3:7])
        g.cmd = np.array([0.5, 0, np.clip(1.5 * wrap(yt - yaw), -0.8, 0.8)], np.float32) * cs
        for _ in range(g.decim):
            w.step_gusts(g.dt)
            w.apply(d)
            g.step()
            k += 1
            if k % steps_per_frame == 0:
                cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.55]
                cam.azimuth = np.degrees(yt) + 180 - 35        # in front of the robot, slightly to its right
                r.update_scene(d, cam)
                sc = r.scene
                if w.mean > 0.1 and sc.ngeom < sc.maxgeom:
                    gm = sc.geoms[sc.ngeom]
                    mujoco.mjv_initGeom(gm, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                                        np.eye(3).ravel(), np.array([0.2, 0.4, 1.0, 0.9], np.float32))
                    p0 = np.array([d.qpos[0], d.qpos[1] - 1.1, 1.2])
                    mujoco.mjv_connector(gm, mujoco.mjtGeom.mjGEOM_ARROW, 0.035, p0,
                                         p0 + np.array([0, 0.25 + 0.03 * w.mean, 0]))
                    sc.ngeom += 1
                status = f"Wind from the robot's left: {w.mean:4.1f} m/s (steady, at 1 m height)"
                if fell_at is not None:
                    status = f"Fell at {wind_at_fall:.0f} m/s wind from the left (baseline: 12.0 m/s over 5 seeds)"
                frames.append(caption(r.render(), "Baseline, no training: Unitree's pretrained walking policy",
                                      status))
        if fell_at is None and g.fallen():
            fell_at, wind_at_fall = d.time, w.mean
        if fell_at is not None and d.time > fell_at + 2.0:
            break
        if d.time > 40:
            break
    r.close()
    print(f"baseline: fell at t={fell_at:.1f} s, wind {wind_at_fall:.1f} m/s, {len(frames)} frames")
    return frames


def trained_clip(name, top, bottom, max_s=None):
    rd = imageio.get_reader(VID / name)
    out = []
    for i, fr in enumerate(rd):
        if max_s and i >= max_s * FPS:
            break
        if fr.shape[:2] != (H, W):
            fr = np.array(Image.fromarray(fr).resize((W, H)))
        out.append(caption(fr, top, bottom))
    rd.close()
    return out


def main():
    ink, ink2, acc = (11, 11, 11), (82, 81, 78), (28, 92, 171)
    frames = []
    frames += card([("Walking in the Wind", 40, True, ink),
                    ("Unitree G1 humanoid in MuJoCo", 22, False, ink2),
                    ("", 12, False, ink),
                    ("1. Baseline: the pretrained walking policy, no training", 19, False, ink),
                    ("2. First wind-trained policy: walk to a goal 10-30 m away", 19, False, ink),
                    ("", 12, False, ink),
                    ("Per-part drag on all 36 body parts, corrected for shielding,", 16, False, ink2),
                    ("calibrated to a drag coefficient of 1.15.", 16, False, ink2)], 5)
    frames += baseline_clip()
    frames += card([("First wind-trained policy", 32, True, ink),
                    ("Fine-tuned from a no-wind walking policy (MuJoCo Playground G1, GPU)", 18, False, ink2),
                    ("Task: walk to the red pole and stop within 0.3 m, in wind", 18, False, ink2),
                    ("Green disc: start.   Blue arrow: wind direction.", 18, False, ink2),
                    ("Stopped early: 20M training steps, wind curriculum still at its first level.", 16, False, acc)], 4)
    frames += trained_clip("play_000020070400_wind10.mp4", "Trained policy: steady 10 m/s wind",
                           "Reaches the goal 14 m away in 23 s. No falls in 8 of 8 test episodes at 10 m/s.")
    frames += trained_clip("play_000020070400_wind15.mp4", "Trained policy: steady 15 m/s wind",
                           "Longest of 8 test episodes; 5 of 8 fell at 15 m/s, none reached the goal yet.", max_s=24)
    frames += card([("Where it stands", 32, True, ink),
                    ("Baseline (no training), walking: falls at 12-19 m/s depending on wind", 18, False, ink),
                    ("direction; 9.6-15.3 m/s with gusts. Wind from the left is the weak side.", 18, False, ink),
                    ("", 10, False, ink),
                    ("Trained (preliminary, 20M steps): reaches goals with no falls in calm", 18, False, ink),
                    ("air and at 10 m/s; at 15 m/s 5 of 8 episodes fall.", 18, False, ink),
                    ("", 10, False, ink),
                    ("Next: longer training into gusts and hurricane-level wind (about 20 m/s", 16, False, acc),
                    ("at 1 m height), then a row-by-row comparison with the baseline.", 16, False, acc)], 7)
    imageio.mimwrite(OUT, frames, fps=FPS, codec="libx264", quality=8, macro_block_size=1)
    print(f"{len(frames) / FPS:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()

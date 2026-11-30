"""Offscreen renders of the G1 for the report: the four arm poses, and one frame walking
in wind with per-part drag arrows."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np
from PIL import Image

from g1_wind.circle_unitree import ARM_POSES, UnitreeG1
from g1_wind.wind import WindRamp

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)


def camera(m, d, distance, azimuth, elevation, lookat_z=0.6):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [d.qpos[0], d.qpos[1], lookat_z]
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


class _ScnHolder:
    def __init__(self, m):
        self.user_scn = mujoco.MjvScene(m, maxgeom=400)


def add_user_geoms(scene, user_scn):
    for i in range(user_scn.ngeom):
        if scene.ngeom >= scene.maxgeom:
            break
        src = user_scn.geoms[i]
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], src.type, src.size, src.pos, src.mat.flatten(), src.rgba)
        scene.ngeom += 1


def poses():
    tiles = []
    for arms in ARM_POSES:
        g = UnitreeG1(0.0, 0.0, "29dof", arms)
        mujoco.mj_forward(g.m, g.d)
        g.m.vis.global_.offwidth, g.m.vis.global_.offheight = 1600, 1600
        r = mujoco.Renderer(g.m, height=520, width=360)
        r.update_scene(g.d, camera(g.m, g.d, 2.0, 155, -8))
        tiles.append(r.render())
        r.close()
    Image.fromarray(np.concatenate(tiles, axis=1)).save(OUT / "arm_poses.png")


def wind_frame(speed=9.0, settle=2.0, blow=4.0):
    g = UnitreeG1(0.5, 0.0, "29dof", "down")       # walking straight, wind from its right
    w = WindRamp(g.m, 90.0, 0.0)
    while g.d.time < settle:
        g.step()
    w.set_speed(speed)
    while g.d.time < settle + blow:
        g.step()
    holder = _ScnHolder(g.m)
    from g1_wind import wind as wind_mod
    wind_mod.FORCE_SCALE, wind_mod.TOTAL_SCALE = 0.12, 0.03   # longer arrows for a still image
    w.draw(holder, g.d, g.m.body("pelvis").id, w.part_forces(g.d))
    g.m.vis.global_.offwidth, g.m.vis.global_.offheight = 1600, 1600
    r = mujoco.Renderer(g.m, height=720, width=1100)
    r.update_scene(g.d, camera(g.m, g.d, 3.2, 200, -12, lookat_z=0.55))
    add_user_geoms(r.scene, holder.user_scn)
    Image.fromarray(r.render()[130:600, 200:820]).save(OUT / "wind_arrows.png")   # crop empty sky/floor
    r.close()


if __name__ == "__main__":
    poses()
    wind_frame()
    print("saved", sorted(p.name for p in OUT.glob("*.png")))

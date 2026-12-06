"""Wind shielding and drag calibration for the per-part (ellipsoid) drag model.

Problem: MuJoCo's fluid model gives every body part full drag, even a part hidden behind another
(the far leg behind the near one, the torso behind an arm). With the G1's 36 drag parts the summed
projected area is 1.26x the real silhouette head-on and 2.4x side-on, so the wind force was far
too large (report Section 3.2).

Fix:
  1. Shielding. For wind from each angle around the robot (every 10 deg, relative to its heading),
     render the drag meshes from far upwind (near-orthographic camera) with per-pixel geom labels.
     A part's visible fraction = pixels where it is the front-most surface / pixels it covers when
     drawn alone. At run time each part's drag coefficients are scaled by its visible fraction at
     the current wind angle (interpolated), so the parts together see exactly the silhouette.
  2. Calibration. One global factor k sets the shielded drag so the whole-robot drag coefficient
     on the silhouette, averaged over wind angles, is CD_TARGET (1.15, the middle of the 1.0-1.3
     range for a blunt, human-sized body).

The table is computed once per robot pose (arm pose, waist lean) in the standing posture and
cached in runs/shield/. Parts are matched by "<body>/<mesh>" name, so the table also fits the
rigid-statue model.
"""
from pathlib import Path

import mujoco
import numpy as np

CACHE = Path(__file__).resolve().parent / "runs" / "shield"
CD_TARGET = 1.15
ANGLES = np.arange(0, 360, 10)          # wind-from angle relative to heading: 0 head, +90 from left
RES = 700
DIST = 60.0
VIEW = 1.6                               # m covered by the image (height and width)


def part_list(model):
    """Same part definition as wind.WindRamp / wind_field.WindField."""
    parts = []
    for b in range(1, model.nbody):
        if model.body_mass[b] <= mujoco.mjMINVAL:
            continue
        gs = [g for g in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b])
              if model.geom_fluid[g, 0] > 0]
        parts += [(b, g) for g in gs] if gs else [(b, -1)]
    return parts


def part_name(model, b, g):
    return f"{model.body(b).name}/{model.mesh(model.geom_dataid[g]).name if g >= 0 else 'body'}"


def _yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def compute(model, data):
    """Visible fraction of every part for wind from each angle in ANGLES (robot frame)."""
    from wind import AIR_DENSITY
    from wind_field import WindField

    m = model
    parts = part_list(m)
    gids = np.array([g for _, g in parts])
    m.vis.global_.offwidth = m.vis.global_.offheight = RES
    m.vis.global_.fovy = float(np.degrees(2 * np.arctan(VIEW / 2 / DIST)))
    ext = m.stat.extent
    m.vis.map.znear, m.vis.map.zfar = (DIST - 3) / ext, (DIST + 3) / ext
    group0 = m.geom_group.copy()
    r = mujoco.Renderer(m, RES, RES)
    r.enable_segmentation_rendering()
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = 1
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.65]
    cam.distance, cam.elevation = DIST, 0.0
    px_area = (VIEW / RES) ** 2
    yaw = _yaw(data.qpos[3:7])

    def seg():
        r.update_scene(data, cam, opt)
        s = r.render()
        ids = s[..., 0].astype(np.int64)
        ids[s[..., 1] != int(mujoco.mjtObj.mjOBJ_GEOM)] = -1
        return ids

    frac = np.ones((len(ANGLES), len(parts)))
    sil = np.zeros(len(ANGLES))
    try:
        for k, a in enumerate(ANGLES):
            phi = yaw + np.radians(a)                       # world direction the wind comes from
            cam.azimuth = float(np.degrees(phi) + 180.0)    # camera upwind, looking downwind
            m.geom_group[:] = 5
            m.geom_group[gids[gids >= 0]] = 0
            ids = seg()
            sil[k] = (ids >= 0).sum() * px_area
            vis = np.bincount(ids[ids >= 0], minlength=m.ngeom)
            for i, g in enumerate(gids):
                if g < 0:
                    continue
                m.geom_group[:] = 5
                m.geom_group[g] = 0
                own = (seg() == g).sum()
                frac[k, i] = vis[g] / own if own > 0 else 1.0
    finally:
        m.geom_group[:] = group0
        r.close()

    # whole-robot drag coefficient on the silhouette, raw and shielded (robot at rest, 10 m/s)
    w = WindField(m, 0.0, "uniform")
    q = 0.5 * AIR_DENSITY * 100.0
    cd_raw, cd_sh = np.zeros(len(ANGLES)), np.zeros(len(ANGLES))
    d2 = mujoco.MjData(m)
    d2.qpos[:] = data.qpos
    d2.qvel[:] = 0
    mujoco.mj_forward(m, d2)
    for k, a in enumerate(ANGLES):
        phi = yaw + np.radians(a)
        frm = np.array([np.cos(phi), np.sin(phi), 0.0])
        _, F = w._isolate(d2, lambda i, b, g: -10.0 * frm)
        along = F @ (-frm)
        cd_raw[k] = along.sum() / (q * sil[k])
        cd_sh[k] = (along * frac[k]).sum() / (q * sil[k])
    scale = CD_TARGET / cd_sh.mean()
    return dict(angles=ANGLES.astype(float), frac=frac, names=np.array([part_name(m, b, g) for b, g in parts]),
                silhouette_m2=sil, cd_raw=cd_raw, cd_shielded=cd_sh, scale=scale, cd_target=CD_TARGET)


def cache_path(arms="down", waist_deg=0.0, model="29dof"):
    if model == "12dof":                     # fixed upper body: arms / waist do not apply
        return CACHE / "12dof.npz"
    return CACHE / f"{arms}_w{int(round(waist_deg)):+d}.npz"


def get(arms="down", waist_deg=0.0, build=True, model="29dof"):
    """Load the shielding table for a model / arm pose / waist lean, computing it if needed."""
    p = cache_path(arms, waist_deg, model)
    if p.exists():
        z = np.load(p)
        return {k: z[k] for k in z.files}
    if not build:
        raise FileNotFoundError(p)
    from circle_unitree import UnitreeG1
    g = UnitreeG1(0, 0, model, arms, np.radians(waist_deg))
    mujoco.mj_forward(g.m, g.d)
    t = compute(g.m, g.d)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(p, **t)
    return t


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["down"])
    ap.add_argument("--waist", nargs="+", type=float, default=[0.0])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for arms in a.arms:
        for wd in a.waist:
            if a.force and cache_path(arms, wd).exists():
                cache_path(arms, wd).unlink()
            t = get(arms, wd)
            i0, i90 = 0, 9
            print(f"{arms} waist {wd:+.0f}: scale {t['scale']:.3f} | Cd raw head {t['cd_raw'][i0]:.2f} side "
                  f"{t['cd_raw'][i90]:.2f} | shielded head {t['cd_shielded'][i0]:.2f} side {t['cd_shielded'][i90]:.2f} "
                  f"| final head {t['cd_shielded'][i0] * t['scale']:.2f} side {t['cd_shielded'][i90] * t['scale']:.2f} "
                  f"| silhouette head {t['silhouette_m2'][i0]:.3f} side {t['silhouette_m2'][i90]:.3f} m2 "
                  f"| min visible fraction head {t['frac'][i0].min():.2f} side {t['frac'][i90].min():.2f}")

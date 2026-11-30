"""Export the baseline drag model (29-joint G1, arms down, corrected drag) for the MJX port,
plus reference forces from the CPU implementation (wind_field.WindField) for the comparison.

    python export_drag_parts.py      # -> g1_wind/drag_parts_down.npz, g1_wind/drag_reference.npz

Parts table (one row per drag part, same order as WindField.parts):
  body      body name          pos, quat   geom frame in the body frame
  size      ellipsoid semi-axes (mju_geomSemiAxes)   fluid   the 12 geom_fluid coefficients
  frac      visible fraction [angle, part] (shield table)   angles, scale   shield angles / calibration
Reference cases: standing pose and random "mid-stride" poses with random body velocities, wind from
0/45/90/135/180/-90 deg relative to the heading at 3, 10, 20 and 35 m/s, uniform and log profile.
Stored per case: qpos (legs + free joint), qvel, wind velocity at 1 m, profile, total world force,
moment about the pelvis origin, and per-part forces.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from g1_wind import shield  # noqa: E402
from g1_wind.circle_unitree import build_model  # noqa: E402
from g1_wind.wind_field import WindField  # noqa: E402

OUT = ROOT / "g1_wind"


def semiaxes(m, g):
    s, t = m.geom_size[g], m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return np.array([s[0]] * 3)
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return np.array([s[0], s[0], s[1] + s[0]])
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return np.array([s[0], s[0], s[1]])
    return s.copy()


def main():
    m = build_model("29dof", "down", 0.0, "training")
    d = mujoco.MjData(m)
    sh = shield.get("down", 0.0, model="29dof")
    w = WindField(m, 90.0, "uniform", shield=sh)
    assert all(g >= 0 for _, g in w.parts), "inertia-box parts not supported in the port"
    names = [shield.part_name(m, b, g) for b, g in w.parts]
    idx = {n: i for i, n in enumerate(sh["names"])}
    frac = np.asarray(sh["frac"])[:, [idx[n] for n in names]]
    np.savez(OUT / "drag_parts_down.npz",
             body=np.array([m.body(b).name for b, _ in w.parts]), part=np.array(names),
             pos=np.array([m.geom_pos[g] for _, g in w.parts]), quat=np.array([m.geom_quat[g] for _, g in w.parts]),
             size=np.array([semiaxes(m, g) for _, g in w.parts]), fluid=np.array([m.geom_fluid[g] for _, g in w.parts]),
             frac=frac, angles=np.asarray(sh["angles"]), scale=float(sh["scale"]),
             density=1.225, viscosity=float(m.opt.viscosity), z_ref=1.0, z0=0.03)
    print(len(w.parts), "parts; scale", float(sh["scale"]), "viscosity", m.opt.viscosity)

    leg_q = np.array([m.jnt_qposadr[m.joint(n).id] for n in
                      [f"{s}_{j}_joint" for s in ("left", "right") for j in
                       ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]])
    default = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2)
    rng = np.random.default_rng(0)
    poses = []
    q = d.qpos.copy()
    q[2], q[leg_q] = 0.78, default
    poses.append((q.copy(), np.zeros(m.nv)))
    for _ in range(3):
        q = d.qpos.copy()
        yaw = rng.uniform(-np.pi, np.pi)
        q[0:3] = [rng.uniform(-1, 1), rng.uniform(-1, 1), 0.76]
        q[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        q[leg_q] = default + rng.normal(0, 0.25, 12)
        v = np.zeros(m.nv)
        v[0:3] = rng.normal(0, 0.5, 3)
        v[3:6] = rng.normal(0, 0.8, 3)
        v[6:] = rng.normal(0, 2.0, m.nv - 6)
        poses.append((q, v))

    rows = dict(qpos=[], qvel=[], wind=[], profile=[], speed=[], angle=[], force=[], moment=[], part_force=[],
                visible=[], xpos=[], xmat=[], xipos=[], cvel=[], subtree_com=[])
    for pi, (q, v) in enumerate(poses):
        d.qpos[:], d.qvel[:] = q, v
        mujoco.mj_forward(m, d)
        yaw = np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))
        for prof in ("uniform", "log"):
            w.profile = prof
            for ang in (0, 45, 90, 135, 180, -90):
                for U in (3.0, 10.0, 20.0, 35.0):
                    frm = yaw + np.radians(ang)                       # world direction the wind comes from
                    w.vel_ref = -U * np.array([np.cos(frm), np.sin(frm), 0.0])
                    w._last_rel = None
                    w.update_shield(d)
                    z = w.part_heights(d)
                    tot, F = w._isolate(d, lambda i, b, g: w.vel_ref * w.profile_factor(z[i]))
                    # generalized force on the free joint -> world force and moment about the pelvis origin
                    rows["qpos"].append(q)
                    rows["qvel"].append(v)
                    rows["wind"].append(w.vel_ref.copy())
                    rows["profile"].append(prof)
                    rows["speed"].append(U)
                    rows["angle"].append(ang)
                    rows["force"].append(tot[0:3].copy())
                    rows["moment"].append(d.xmat[1].reshape(3, 3) @ tot[3:6])   # free-joint torque is body-local
                    rows["part_force"].append(F)
                    rows["visible"].append(w.visible.copy())
                    for k in ("xpos", "xmat", "xipos", "cvel", "subtree_com"):
                        rows[k].append(getattr(d, k).copy())
    np.savez(OUT / "drag_reference.npz", **{k: np.array(v) for k, v in rows.items()},
             body_names=np.array([m.body(b).name for b in range(m.nbody)]),
             qpos_names=np.array([m.joint(j).name for j in range(m.njnt)]),
             qpos_adr=np.array([m.jnt_qposadr[j] for j in range(m.njnt)]),
             dof_adr=np.array([m.jnt_dofadr[j] for j in range(m.njnt)]))
    print(len(rows["force"]), "reference cases")


if __name__ == "__main__":
    main()

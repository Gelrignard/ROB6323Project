"""Wind for MJX: the baseline's per-part drag model in JAX, applied as per-body external forces.

MJX implements only MuJoCo's inertia-box fluid model, so MuJoCo's ellipsoid fluid model
(engine_passive.c: mj_ellipsoidFluidModel, mj_addedMassForces, mj_viscousForces, MuJoCo 3.4.0) is
ported here term by term and applied through data.xfrc_applied. The drag parts, their ellipsoids,
fluid coefficients, shielding table and calibration come from the CPU baseline model
(export_drag_parts.py -> g1_wind/drag_parts_down.npz), mapped onto the target model by body name.

Same wind as wind_field.WindField:
  - direction: horizontal; wind_ref is the wind velocity at z_ref = 1 m;
  - profile: uniform, or log  u(z) = u_ref ln(z/z0) / ln(z_ref/z0)  (z0 = 0.03 m) per part height;
  - shielding: each part's blunt/slender/angular/Kutta/Magnus coefficients x calibration scale x its
    visible fraction at the wind angle relative to the pelvis heading (linear in 10 deg bins);
  - Dryden gusts (MIL-HDBK-1797 low altitude, horizontal): along / cross shaping filters advected at
    the mean wind, integrated with Euler-Maruyama exactly as WindField._dryden_step.
"""
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

HERE = Path(__file__).resolve().parent
FT = 0.3048


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class DragModel:
    def __init__(self, body_names, parts=HERE / "drag_parts_down.npz", root_body="pelvis"):
        """body_names: body names of the target model, in body-id order."""
        z = np.load(parts)
        idx = {n: i for i, n in enumerate(body_names)}
        missing = sorted({b for b in z["body"] if b not in idx})
        if missing:
            raise ValueError(f"target model lacks bodies {missing}")
        self.n = len(z["body"])
        self.nbody = len(body_names)
        self.body = jp.array([idx[b] for b in z["body"]])
        self.root = idx[root_body]
        self.pos = jp.array(z["pos"])
        self.rot = jp.array(np.stack([_quat_to_mat(q) for q in z["quat"]]))
        s = np.asarray(z["size"], float)
        self.size = jp.array(s)
        f = np.asarray(z["fluid"], float)
        self.interaction = jp.array(f[:, 0])
        self.coef = jp.array(f[:, 1:6])              # blunt, slender, angular, kutta, magnus (shield-scaled)
        self.vmass, self.vinert = jp.array(f[:, 6:9]), jp.array(f[:, 9:12])
        fr = np.asarray(z["frac"], float)
        self.frac = jp.array(np.vstack([fr, fr[:1]]))          # periodic: 0..360 deg
        self.bin = float(z["angles"][1] - z["angles"][0])
        self.scale = float(z["scale"])
        self.rho, self.mu = float(z["density"]), float(z["viscosity"])
        self.z_ref, self.z0 = float(z["z_ref"]), float(z["z0"])
        # geometry constants (mj_viscousForces)
        self.volume = jp.array(4 / 3 * np.pi * s.prod(1))
        dmax, dmin = s.max(1), s.min(1)
        dmid = s.sum(1) - dmax - dmin
        self.A_max = jp.array(np.pi * dmax * dmid)
        self.I_max = jp.array(8 / 15 * np.pi * dmid * dmax ** 4)
        II = np.stack([8 / 15 * np.pi * s[:, k] * np.maximum(s[:, (k + 1) % 3], s[:, (k + 2) % 3]) ** 4
                       for k in range(3)], 1)
        self.II = jp.array(II)
        eqD = 2 / 3 * s.sum(1)
        self.lin_visc = jp.array(3 * np.pi * eqD)
        self.ang_visc = jp.array(np.pi * eqD ** 3)

    # ------------------------------------------------------------------ helpers
    def visible(self, wind_ref, pelvis_quat):
        """Visible fraction of every part for the wind's direction relative to the pelvis heading."""
        w, x, y, z = pelvis_quat
        yaw = jp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        calm = wind_ref[0] ** 2 + wind_ref[1] ** 2 < 1e-12
        rel = jp.where(calm, 0.0, jp.degrees(jp.arctan2(-wind_ref[1], -wind_ref[0]) - yaw) % 360.0)
        k = jp.clip(jp.floor(rel / self.bin).astype(int), 0, self.frac.shape[0] - 2)
        a = rel / self.bin - k
        return (1 - a) * self.frac[k] + a * self.frac[k + 1]

    def profile_factor(self, zpos, log_profile):
        zz = jp.maximum(zpos, self.z0 * 1.0001)
        f = jp.maximum(0.0, jp.log(zz / self.z0) / jp.log(self.z_ref / self.z0))
        return jp.where(log_profile, f, 1.0)

    # ------------------------------------------------------------------ forces
    def part_wrenches(self, xpos, xmat, cvel, subtree_com, wind_ref, log_profile, pelvis_quat, cd_scale=1.0):
        """Per-part world force (n,3), torque (n,3) and application point (n,3).

        xpos (nbody,3), xmat (nbody,3,3), cvel (nbody,6) [ang, lin at subtree_com of the root body],
        subtree_com (nbody,3). wind_ref (3,) wind velocity at z_ref. cd_scale: extra drag factor
        (domain randomization)."""
        b = self.body
        Rb = xmat[b]
        Rg = Rb @ self.rot                                         # geom frames (n,3,3)
        p = xpos[b] + jp.einsum("nij,nj->ni", Rb, self.pos)        # geom centres
        omega = cvel[b, :3]
        v = cvel[b, 3:] + jp.cross(omega, p - subtree_com[self.root])
        wind = wind_ref[None, :] * self.profile_factor(p[:, 2], log_profile)[:, None]
        lin = jp.einsum("nji,nj->ni", Rg, v - wind)                # local frame (R^T x)
        ang = jp.einsum("nji,nj->ni", Rg, omega)
        k = self.coef * (self.scale * self.visible(wind_ref, pelvis_quat) * cd_scale)[:, None]
        blunt, slender, angd, kutta, magnus = (k[:, i] for i in range(5))
        rho, s = self.rho, self.size

        # added-mass forces (mj_addedMassForces, no acceleration term)
        vlm = rho * self.vmass * lin
        vam = rho * self.vinert * ang
        f_ang = jp.cross(vlm, lin) + jp.cross(vam, ang)
        f_lin = jp.cross(vlm, ang)

        # lift and drag (mj_viscousForces)
        magnus_f = jp.cross(ang, lin) * (magnus * rho * self.volume)[:, None]
        s0, s1, s2 = s[:, 0], s[:, 1], s[:, 2]
        l0, l1, l2 = lin[:, 0], lin[:, 1], lin[:, 2]
        proj_denom = (s1 * s2) ** 4 * l0 ** 2 + (s2 * s0) ** 4 * l1 ** 2 + (s0 * s1) ** 4 * l2 ** 2
        proj_num = (s1 * s2 * l0) ** 2 + (s2 * s0 * l1) ** 2 + (s0 * s1 * l2) ** 2
        mjMINVAL = 1e-15
        A_proj = jp.pi * jp.sqrt(proj_denom / jp.maximum(mjMINVAL, proj_num))
        norm = jp.stack([(s1 * s2) ** 2 * l0, (s2 * s0) ** 2 * l1, (s0 * s1) ** 2 * l2], 1)
        speed = jp.sqrt(jp.sum(lin ** 2, 1) + 1e-30)
        cos_alpha = proj_num / jp.maximum(mjMINVAL, speed * proj_denom)
        kutta_circ = jp.cross(norm, lin) * (kutta * rho * cos_alpha * A_proj)[:, None]
        kutta_f = jp.cross(kutta_circ, lin)
        mom_visc = ang * (angd[:, None] * self.II + slender[:, None] * (self.I_max[:, None] - self.II))
        drag_lin = self.mu * self.lin_visc + rho * speed * (A_proj * blunt + slender * (self.A_max - A_proj))
        drag_ang = self.mu * self.ang_visc + rho * jp.sqrt(jp.sum(mom_visc ** 2, 1) + 1e-30)
        f_ang = f_ang - drag_ang[:, None] * ang
        f_lin = f_lin + magnus_f + kutta_f - drag_lin[:, None] * lin

        c = self.interaction[:, None]
        F = jp.einsum("nij,nj->ni", Rg, f_lin * c)
        T = jp.einsum("nij,nj->ni", Rg, f_ang * c)
        return F, T, p

    def xfrc(self, xpos, xmat, xipos, cvel, subtree_com, wind_ref, log_profile, pelvis_quat, cd_scale=1.0):
        """xfrc_applied (nbody, 6): force and torque at each body's centre of mass (world frame)."""
        F, T, p = self.part_wrenches(xpos, xmat, cvel, subtree_com, wind_ref, log_profile, pelvis_quat, cd_scale)
        T = T + jp.cross(p - xipos[self.body], F)
        out = jp.zeros((self.nbody, 6))
        out = out.at[self.body, :3].add(F)
        return out.at[self.body, 3:].add(T)


# ---------------------------------------------------------------------- Dryden gusts
H_FT = max(1.0 / FT, 10.0)
_K = 0.177 + 0.000823 * H_FT
L_U = H_FT / _K ** 1.2 * FT                 # 23.1 m
L_V = L_U / 2
SIGMA_RATIO = 0.1 / _K ** 0.4               # sigma / mean wind = 0.196


def dryden_step(state, mean, dt, key):
    """One Euler-Maruyama step of the along (1 state) and cross (2 states) Dryden filters.

    state (3,): [x_u, x_v0, x_v1]. Returns (new_state, (along, cross) gust velocities in m/s)."""
    V = jp.maximum(mean, 1.0)
    tu = L_U / V
    b, c = 2 * L_V / V, 2 * jp.sqrt(3.0) * L_V / V
    n = jax.random.normal(key, (2,)) * jp.sqrt(dt)
    xu = state[0] + (-state[0] / tu) * dt + n[0]
    x0 = state[1] + state[2] * dt
    x1 = state[2] + (-state[1] / b ** 2 - 2 * state[2] / b) * dt + n[1]
    gu = (xu / tu) * jp.sqrt(2 * tu)                          # unit variance: var(x_u / tu) = 1 / (2 tu)
    var_v = (1 + c ** 2 / b ** 2) / (4 * b)                   # output variance of (1 + c s) / (1 + b s)^2
    gv = ((x0 + c * x1) / b ** 2) / jp.sqrt(var_v)
    s = SIGMA_RATIO * mean
    return jp.array([xu, x0, x1]), (s * gu, s * gv)


def wind_velocity(mean, direction, gust_uv, gusts_on):
    """Wind velocity at z_ref: mean (+ along gust, clipped at 0) along direction (unit, horizontal) plus
    the cross gust along the horizontal normal."""
    along = jp.maximum(mean + jp.where(gusts_on, gust_uv[0], 0.0), 0.0)
    cross = jp.where(gusts_on, gust_uv[1], 0.0)
    nrm = jp.array([-direction[1], direction[0], 0.0])
    return along * direction + cross * nrm

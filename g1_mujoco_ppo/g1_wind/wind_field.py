"""Realistic wind field and balance measures for the G1 wind experiments.

WindField
    Horizontal wind from a fixed direction with
      - a vertical profile: 'uniform' (same speed at every height) or 'log' (atmospheric
        boundary layer: u(z) = u_ref * ln(z/z0) / ln(z_ref/z0), zero below z0), and
      - optional gusts: along-wind and cross-wind turbulence as Ornstein-Uhlenbeck processes
        with turbulence intensity I (std / mean) and an integral time scale tau.
    Drag uses the same per-shape (ellipsoid) MuJoCo model as wind.py. With a uniform profile
    MuJoCo's built-in opt.wind is used. With a log profile every part feels the wind at its
    own height: each part's generalized force is computed separately (scratch model, other
    parts masked out) and the sum is applied through qfrc_applied, with the main model's air
    density set to 0 so nothing is counted twice.

Balance measures (support_margins)
    CoP margin   distance from the center of pressure to the edge of the support polygon
                 (convex hull of robot-floor contact points); > 0 inside.
    XCoM margin  same for the extrapolated center of mass x = c + v / sqrt(g / c_z)
                 (Hof 2005); < 0 means a step is needed to recover.
"""
import copy

import mujoco
import numpy as np

from g1_wind.wind import AIR_DENSITY, AIR_VISCOSITY, body_group

G = 9.81


class WindField:
    def __init__(self, model, direction_deg=90.0, profile="uniform", z_ref=1.0, z0=0.03,
                 gust_intensity=0.0, gust_tau=2.0, gust_model="ou", rng=None, shield=None):
        """gust_model: 'ou' (Ornstein-Uhlenbeck, intensity gust_intensity, time scale gust_tau) or
        'dryden' (MIL-HDBK-1797 low-altitude Dryden spectra for the horizontal components, see
        _dryden_setup; gust_intensity is ignored).
        shield: a shielding table from shield.get() (visible fraction of every part against wind
        angle, plus a calibration scale). When given, every part's drag coefficients are scaled by
        scale x its visible fraction at the current wind angle relative to the pelvis heading
        (updated in apply()). None = the original model (full drag on every part)."""
        self.model = model
        self.dir = np.array([np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg)), 0.0])
        self.cross = np.array([-self.dir[1], self.dir[0], 0.0])
        self.profile, self.z_ref, self.z0 = profile, z_ref, z0
        self.I, self.tau = gust_intensity, gust_tau
        self.gust_model = gust_model
        self.rng = rng or np.random.default_rng(0)
        self.mean = 0.0
        self.gust = np.zeros(2)          # OU states (unit variance): along-wind, cross-wind
        self.vel_ref = np.zeros(3)       # current wind velocity at z_ref (m/s)
        if gust_model == "dryden":
            self._dryden_setup()
        model.opt.viscosity = AIR_VISCOSITY
        model.opt.density = AIR_DENSITY if profile == "uniform" else 0.0

        # Drag parts (same definition as wind.WindRamp) and a scratch copy with air density on.
        self.parts = []
        for b in range(1, model.nbody):
            if model.body_mass[b] <= mujoco.mjMINVAL:
                continue
            gs = [g for g in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b])
                  if model.geom_fluid[g, 0] > 0]
            self.parts += [(b, g) for g in gs] if gs else [(b, -1)]
        self.part_group = [body_group(model.body(b).name) for b, _ in self.parts]
        self._m = copy.deepcopy(model)
        self._m.opt.density = AIR_DENSITY
        self._d = mujoco.MjData(self._m)
        self._mass = model.body_mass.copy()
        self._flag = model.geom_fluid[:, 0].copy()
        self.last_part_forces = np.zeros((len(self.parts), 3))
        self.shield = None
        if shield is not None:
            from g1_wind.shield import part_name
            idx = {n: i for i, n in enumerate(shield["names"])}
            names = [part_name(model, b, g) for b, g in self.parts]
            missing = [n for n in names if n not in idx]
            if missing:
                raise ValueError(f"shield table lacks parts: {missing[:3]}")
            ang = np.asarray(shield["angles"], float)
            fr = np.asarray(shield["frac"], float)[:, [idx[n] for n in names]]
            self._sh_ang = np.r_[ang, 360.0]                    # periodic
            self._sh_frac = np.vstack([fr, fr[:1]])
            self._sh_scale = float(shield["scale"])
            self._sh_geoms = np.array([g for _, g in self.parts])
            self._sh_ok = self._sh_geoms >= 0
            self._coef = model.geom_fluid[:, 1:6].copy()
            self.shield = shield
            self.visible = np.ones(len(self.parts))
            self._last_rel = None

    # ------------------------------------------------------------------ shielding
    def update_shield(self, data):
        """Scale each part's drag coefficients for the current wind angle (relative to the pelvis)."""
        if self.shield is None:
            return
        v = self.vel_ref[:2]
        if v @ v < 1e-12:
            rel = 0.0
        else:
            w, x, y, z = data.qpos[3:7]
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            rel = np.degrees(np.arctan2(-v[1], -v[0]) - yaw) % 360.0
        if self._last_rel is not None and abs(rel - self._last_rel) < 0.25:
            return
        self._last_rel = rel
        k = min(int(rel // 10.0), len(self._sh_ang) - 2)
        a = (rel - self._sh_ang[k]) / (self._sh_ang[k + 1] - self._sh_ang[k])
        f = (1 - a) * self._sh_frac[k] + a * self._sh_frac[k + 1]
        self.visible = f
        g = self._sh_geoms[self._sh_ok]
        c = self._coef[g] * (self._sh_scale * f[self._sh_ok])[:, None]
        self.model.geom_fluid[g, 1:6] = c
        self._m.geom_fluid[g, 1:6] = c

    # ------------------------------------------------------------------ wind velocity
    def profile_factor(self, z):
        if self.profile == "uniform":
            return 1.0
        z = max(float(z), self.z0 * 1.0001)
        return max(0.0, np.log(z / self.z0) / np.log(self.z_ref / self.z0))

    # ------------------------------------------------------------------ Dryden gusts
    FT = 0.3048

    def _dryden_setup(self):
        """MIL-HDBK-1797 low-altitude Dryden model, horizontal components only (the wind stays
        parallel to the ground). Altitude h is the reference height, clamped to the model's
        10 ft minimum:
            L_u = 2 L_v = h / (0.177 + 0.000823 h)^1.2          (h, L in ft)
            sigma_u = sigma_v = 0.1 W20 / (0.177 + 0.000823 h)^0.4   (W20 = mean wind)
            H_u(s) = sigma_u sqrt(2 L_u / (pi V)) / (1 + (L_u/V) s)
            H_v(s) = sigma_v sqrt(2 L_v / (pi V)) (1 + 2 sqrt(3) (L_v/V) s) / (1 + 2 (L_v/V) s)^2
        For a ground robot the turbulence is advected past it at the mean wind speed (Taylor's
        frozen turbulence), so V = mean wind (at least 1 m/s). Each filter is integrated as a
        state-space system driven by unit white noise and scaled to the exact sigma via its
        steady-state (Lyapunov) variance."""
        h_ft = max(self.z_ref / self.FT, 10.0)
        k = 0.177 + 0.000823 * h_ft
        self.L_u = h_ft / k ** 1.2 * self.FT
        self.L_v = self.L_u / 2
        self.sigma_ratio = 0.1 / k ** 0.4            # sigma_u / W20 (= sigma_v / W20)
        self._dx_u = np.zeros(1)
        self._dx_v = np.zeros(2)
        self._dryden_V = None

    @staticmethod
    def _lyap_var(A, B, C):
        n = A.shape[0]
        I = np.eye(n)
        P = np.linalg.solve(np.kron(I, A) + np.kron(A, I), -(B @ B.T).reshape(-1)).reshape(n, n)
        return (C @ P @ C.T).item()

    def _dryden_mats(self, V):
        tu = self.L_u / V
        Au, Bu, Cu = np.array([[-1 / tu]]), np.array([[1.0]]), np.array([[1 / tu]])
        b, c = 2 * self.L_v / V, 2 * np.sqrt(3) * self.L_v / V
        Av = np.array([[0.0, 1.0], [-1 / b ** 2, -2 / b]])
        Bv = np.array([[0.0], [1.0]])
        Cv = np.array([[1 / b ** 2, c / b ** 2]])
        self._mu = (Au, Bu, Cu, 1 / np.sqrt(self._lyap_var(Au, Bu, Cu)))
        self._mv = (Av, Bv, Cv, 1 / np.sqrt(self._lyap_var(Av, Bv, Cv)))
        self._dryden_V = V

    def _dryden_step(self, dt):
        V = max(self.mean, 1.0)
        if self._dryden_V is None or abs(V - self._dryden_V) > 1e-6:
            self._dryden_mats(V)
        out = []
        for x, (A, B, C, norm) in ((self._dx_u, self._mu), (self._dx_v, self._mv)):
            x += (A @ x) * dt + B[:, 0] * np.sqrt(dt) * self.rng.standard_normal()
            out.append((C @ x).item() * norm)        # unit-variance gust shape
        return out

    def step_gusts(self, dt):
        if self.gust_model == "dryden":
            gu, gv = self._dryden_step(dt)
            s = self.sigma_ratio * self.mean
            along, crossv = self.mean + s * gu, s * gv
        else:
            if self.I > 0:
                a = np.exp(-dt / self.tau)
                self.gust = a * self.gust + np.sqrt(1 - a * a) * self.rng.standard_normal(2)
            # cross-wind turbulence ~0.75 of along-wind (typical boundary-layer ratio)
            along = self.mean * (1 + self.I * self.gust[0])
            crossv = self.mean * 0.75 * self.I * self.gust[1]
        self.vel_ref = max(along, 0.0) * self.dir + crossv * self.cross
        if self.profile == "uniform":
            self.model.opt.wind[:] = self.vel_ref

    # ------------------------------------------------------------------ forces
    def _isolate(self, data, wind_for_part):
        """Per-part forces in the scratch model. Returns (generalized force sum, (n,3) world forces)."""
        m, d = self._m, self._d
        d.qpos[:], d.qvel[:] = data.qpos, data.qvel
        m.body_mass[:] = 0.0
        m.geom_fluid[:, 0] = 0.0
        total = np.zeros(m.nv)
        F = np.zeros((len(self.parts), 3))
        for i, (b, g) in enumerate(self.parts):
            m.body_mass[b] = self._mass[b]
            if g >= 0:
                m.geom_fluid[g, 0] = self._flag[g]
            m.opt.wind[:] = wind_for_part(i, b, g)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_comVel(m, d)
            mujoco.mj_passive(m, d)
            total += d.qfrc_fluid
            F[i] = d.qfrc_fluid[0:3]
            m.body_mass[b] = 0.0
            if g >= 0:
                m.geom_fluid[g, 0] = 0.0
        return total, F

    def part_heights(self, data):
        return np.array([data.geom_xpos[g][2] if g >= 0 else data.xipos[b][2] for b, g in self.parts])

    def apply(self, data):
        """Call before every mj_step. Updates shielding; for the log profile, computes and applies the drag."""
        self.update_shield(data)
        if self.profile == "uniform":
            data.qfrc_applied[:] = 0.0
            return
        z = self.part_heights(data)
        total, F = self._isolate(data, lambda i, b, g: self.vel_ref * self.profile_factor(z[i]))
        data.qfrc_applied[:] = total
        self.last_part_forces = F

    def part_forces(self, data):
        """World-frame air force on every part at the current state (for logging)."""
        if self.profile == "uniform":
            _, F = self._isolate(data, lambda i, b, g: self.vel_ref)
            self.last_part_forces = F
        return self.last_part_forces

    def part_points(self, data):
        return np.array([data.geom_xpos[g] if g >= 0 else data.xipos[b] for b, g in self.parts])


# ---------------------------------------------------------------------- balance measures
def _hull(points):
    """2D convex hull (Andrew's monotone chain), counter-clockwise, no repeated end point."""
    pts = sorted(set(map(tuple, np.round(points, 6))))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def signed_margin(hull, p):
    """Signed distance from p to the boundary of a CCW convex polygon (> 0 inside).
    Degenerate hulls (point / segment) give minus the distance to them."""
    p = np.asarray(p, dtype=float)
    if len(hull) == 0:
        return np.nan
    if len(hull) == 1:
        return -float(np.linalg.norm(p - hull[0]))
    if len(hull) == 2:
        a, b = hull
        t = np.clip(np.dot(p - a, b - a) / max(np.dot(b - a, b - a), 1e-12), 0, 1)
        return -float(np.linalg.norm(p - (a + t * (b - a))))
    dists = []
    inside = True
    for i in range(len(hull)):
        a, b = hull[i], hull[(i + 1) % len(hull)]
        e = b - a
        n = np.array([e[1], -e[0]]) / max(np.linalg.norm(e), 1e-12)   # outward normal for CCW
        s = -np.dot(p - a, n)                                          # > 0 inside this edge
        if s < 0:
            inside = False
        t = np.clip(np.dot(p - a, e) / max(np.dot(e, e), 1e-12), 0, 1)
        dists.append(np.linalg.norm(p - (a + t * e)))
    dmin = float(min(dists))
    return dmin if inside else -dmin


_cf = np.zeros(6)


def contact_summary(m, d, floor_id, foot_bodies, com_body=1, min_force=1.0):
    """Everything the 500 Hz log needs from the contacts, in one pass.
    Returns (left_foot_force, right_foot_force, cop_x, cop_y, cop_margin, xcom_margin)."""
    pts, fz, foot_f = [], [], [0.0, 0.0]
    for i in range(d.ncon):
        c = d.contact[i]
        if floor_id not in (c.geom1, c.geom2):
            continue
        mujoco.mj_contactForce(m, d, i, _cf)
        b = m.geom_bodyid[c.geom2 if c.geom1 == floor_id else c.geom1]
        for k, fb in enumerate(foot_bodies):
            if b == fb:
                foot_f[k] += _cf[0]
        if _cf[0] > min_force:
            pts.append(c.pos[:2].copy())
            fz.append(_cf[0])
    if not pts:
        return foot_f[0], foot_f[1], np.nan, np.nan, np.nan, np.nan
    pts, fz = np.array(pts), np.array(fz)
    cop = (fz[:, None] * pts).sum(0) / fz.sum()
    hull = _hull(pts)
    com = d.subtree_com[com_body]
    mujoco.mj_subtreeVel(m, d)
    v = d.subtree_linvel[com_body]
    xcom = com[:2] + v[:2] / np.sqrt(G / max(com[2], 0.05))
    return foot_f[0], foot_f[1], cop[0], cop[1], signed_margin(hull, cop), signed_margin(hull, xcom)


def support_margins(m, d, floor_id, com_body=1, min_force=1.0):
    """Returns (cop_margin, xcom_margin, cop_xy, n_contact_points, total_normal_force)."""
    pts, fz = [], []
    for i in range(d.ncon):
        c = d.contact[i]
        if floor_id not in (c.geom1, c.geom2):
            continue
        mujoco.mj_contactForce(m, d, i, _cf)
        if _cf[0] > min_force:
            pts.append(c.pos[:2].copy())
            fz.append(_cf[0])
    if not pts:
        return np.nan, np.nan, (np.nan, np.nan), 0, 0.0
    pts, fz = np.array(pts), np.array(fz)
    cop = (fz[:, None] * pts).sum(0) / fz.sum()
    hull = _hull(pts)
    com = d.subtree_com[com_body]
    mujoco.mj_subtreeVel(m, d)                 # whole-robot COM velocity
    v = d.subtree_linvel[com_body]
    w0 = np.sqrt(G / max(com[2], 0.05))
    xcom = com[:2] + v[:2] / w0
    return signed_margin(hull, cop), signed_margin(hull, xcom), cop, len(pts), float(fz.sum())

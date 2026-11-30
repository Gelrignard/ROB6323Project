"""Constant-direction, ramping wind using MuJoCo's fluid (air drag) model.

Setting model.opt.density turns on aerodynamic forces; model.opt.wind is the air velocity
in the world frame. Wind here is horizontal (parallel to the ground), comes from a fixed
direction, and its speed rises linearly until the robot falls.

Drag model: by default MuJoCo approximates each BODY as a box with the same inertia,
which ignores shape and lumps rigidly attached parts (e.g. a head) together.
`enable_shape_drag` switches every body to MuJoCo's ellipsoid model instead: each
visual mesh gets its own fitted ellipsoid with blunt + slender drag, angular drag,
Kutta lift, Magnus lift and added mass, so every part of the robot (head, hands,
each arm segment, ...) contributes according to its actual shape, pose and velocity.
"""
import copy

import mujoco
import numpy as np

AIR_DENSITY = 1.225      # kg/m^3, sea level
AIR_VISCOSITY = 1.8e-5   # Pa*s
FORCE_SCALE = 0.03       # arrow length in metres per newton (per-part arrows)
TOTAL_SCALE = 0.015      # arrow length in metres per newton (total-force arrow)
PART_CLEARANCE = 0.25    # per-part arrows stop this far (m) from the part's center
TOTAL_CLEARANCE = 0.45   # total arrow stops further out so it doesn't overlap the others
MIN_ARROW_N = 0.05       # don't draw arrows for parts with less drag than this
WIND_RGBA = np.array([0.2, 0.6, 1.0, 0.9], dtype=np.float32)
PART_RGBA = np.array([1.0, 0.45, 0.1, 1.0], dtype=np.float32)
TOTAL_RGBA = np.array([0.9, 0.1, 0.1, 0.8], dtype=np.float32)


def enable_shape_drag(spec):
    """Turn on MuJoCo's ellipsoid fluid model for every body in an MjSpec (before compile).

    Per body, the visual geoms (contype = conaffinity = 0) are used since they cover the
    full shape; collision geoms are used only if a body has no visual geoms. Using one set
    per body avoids counting duplicated visual+collision meshes twice."""
    for body in spec.bodies:
        if body.name == "world":
            continue
        geoms = list(body.geoms)
        visual = [g for g in geoms if g.contype == 0 and g.conaffinity == 0]
        for g in visual or geoms:
            g.fluid_ellipsoid = 1
    return spec


def body_group(name):
    if any(k in name for k in ("hip", "knee", "ankle")):
        return "legs"
    if any(k in name for k in ("shoulder", "elbow", "wrist", "hand")):
        return "arms"
    return "torso+head"


class WindRamp:
    def __init__(self, model, direction_deg=90.0, rate=0.5, delay=3.0):
        """
        direction_deg: direction the wind blows TOWARD, in degrees from +x.
        rate:          wind speed increase in m/s per second of sim time.
        delay:         seconds of calm at the start of each episode, so the robot settles first.
        """
        self.model = model
        self.dir = np.array([np.cos(np.radians(direction_deg)), np.sin(np.radians(direction_deg)), 0.0])
        self.rate, self.delay = rate, delay
        model.opt.density = AIR_DENSITY
        model.opt.viscosity = AIR_VISCOSITY
        self.speed = 0.0

        # Every element that receives drag: (body, geom) for ellipsoid-model geoms,
        # (body, -1) for bodies that fall back to the inertia-box model.
        self.parts = []
        for b in range(1, model.nbody):
            if model.body_mass[b] <= mujoco.mjMINVAL:
                continue  # MuJoCo applies no fluid force to massless bodies
            gs = [g for g in range(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b])
                  if model.geom_fluid[g, 0] > 0]
            self.parts += [(b, g) for g in gs] if gs else [(b, -1)]
        self.part_group = [body_group(model.body(b).name) for b, _ in self.parts]

        # Scratch copy for measuring each part's drag on its own (see part_forces).
        self._m = copy.deepcopy(model)
        self._d = mujoco.MjData(self._m)
        self._mass = model.body_mass.copy()
        self._flag = model.geom_fluid[:, 0].copy()

    def update(self, t):
        """Set the wind for sim time t (seconds since the episode started)."""
        self.speed = max(0.0, t - self.delay) * self.rate
        self.model.opt.wind[:] = self.speed * self.dir

    def set_speed(self, speed):
        """Set a fixed wind speed (m/s) along the wind direction."""
        self.speed = float(speed)
        self.model.opt.wind[:] = self.speed * self.dir

    def reset(self):
        self.speed = 0.0
        self.model.opt.wind[:] = 0.0

    def drag_force(self, data):
        """Total force the air applies to the robot along the wind direction (N).

        For a floating base, the free joint's translational generalized force equals the
        sum of world-frame forces on every body in the robot. Note data.qfrc_fluid is from
        the start of the last mj_step; part_forces() evaluates the current state."""
        return float(data.qfrc_fluid[0:3] @ self.dir)

    def part_forces(self, data):
        """World-frame air force on each element of self.parts, shape (len(parts), 3).

        MuJoCo only exposes the summed generalized force, so each part is measured alone
        in a scratch model: other bodies are made massless (skipped by the fluid model)
        and other geoms of the same body have their ellipsoid flag cleared."""
        m, d = self._m, self._d
        m.opt.wind[:] = self.model.opt.wind
        d.qpos[:], d.qvel[:] = data.qpos, data.qvel
        out = np.zeros((len(self.parts), 3))
        m.body_mass[:] = 0.0
        m.geom_fluid[:, 0] = 0.0
        for i, (b, g) in enumerate(self.parts):
            m.body_mass[b] = self._mass[b]
            if g >= 0:
                m.geom_fluid[g, 0] = self._flag[g]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_comVel(m, d)
            mujoco.mj_passive(m, d)
            out[i] = d.qfrc_fluid[0:3]
            m.body_mass[b] = 0.0
            if g >= 0:
                m.geom_fluid[g, 0] = 0.0
        return out

    def part_points(self, data):
        """Where each part's drag acts: the geom center (ellipsoid) or body COM (box)."""
        return np.array([data.geom_xpos[g] if g >= 0 else data.xipos[b] for b, g in self.parts])

    def group_totals(self, forces):
        """Drag along the wind direction summed per body group (legs, arms, torso+head)."""
        totals = {}
        for f, grp in zip(forces, self.part_group):
            totals[grp] = totals.get(grp, 0.0) + float(f @ self.dir)
        return totals

    def draw(self, viewer, data, anchor_body, forces=None):
        """Draw the wind arrow, one arrow per part, and the total drag."""
        scn = viewer.user_scn
        scn.ngeom = 0
        if self.speed <= 0:
            return

        def arrow(start, end, width, rgba):
            if scn.ngeom >= scn.maxgeom or np.linalg.norm(end - start) < 1e-3:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, start, end)
            scn.ngeom += 1

        # Arrows are drawn on the upwind side, pointing INTO the part and stopping short
        # of it, so the body doesn't hide them.
        def push_arrow(point, f, scale, width, rgba, clearance):
            n = np.linalg.norm(f)
            if n < MIN_ARROW_N:
                return
            tip = point - f / n * clearance
            arrow(tip - f * scale, tip, width, rgba)

        # Wind indicator, upwind of the robot.
        base = data.xpos[anchor_body].copy()
        start = base - self.dir * 1.2 + np.array([0, 0, 0.4])
        arrow(start, start + self.dir * (0.2 + 0.04 * self.speed), 0.03, WIND_RGBA)

        if forces is None:
            return
        points = self.part_points(data)
        for f, p in zip(forces, points):
            push_arrow(p, f, FORCE_SCALE, 0.010, PART_RGBA, PART_CLEARANCE)
        mag = np.linalg.norm(forces, axis=1)
        if mag.sum() > 1e-6:
            point = (mag[:, None] * points).sum(0) / mag.sum()
            push_arrow(point, forces.sum(0), TOTAL_SCALE, 0.025, TOTAL_RGBA, TOTAL_CLEARANCE)


def beaufort(speed):
    """Human-readable wind description for a speed in m/s."""
    for limit, name in [(0.5, "calm"), (5.5, "breeze"), (10.8, "fresh breeze"), (13.9, "strong breeze"),
                        (17.2, "near gale"), (20.8, "gale"), (24.5, "strong gale"), (28.5, "storm"),
                        (32.7, "violent storm")]:
        if speed < limit:
            return name
    return "hurricane"

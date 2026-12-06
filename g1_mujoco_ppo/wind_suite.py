"""Pre-training wind experiment suite for the Unitree G1 (pretrained walking policy, no training).

Experiments (arms down unless --arms is given; 5 seeds per case by default):
  1 statue   rigid robot (every leg joint locked at the standing pose): tip-over speed against
             hand calculations, F h = m g d (see statue_validation)
  1 stand    the policy with a zero speed command (it steps in place); heading held fixed
  2 turn     turning in place: 0 m/s forward, +-0.5 rad/s, one full turn per wind level
  3 walk     straight at 0.5 m/s; a heading controller holds a fixed angle to the wind
  4 circle   1 m circles, counter-clockwise and clockwise, one full lap per wind level
  5 lean     waist pitch locked at -10, +10, +20 deg (0 deg = the base cases); stand and walk,
             facing into, away from and sideways to the wind
  7/8 wind conditions: 'uniform' (steady), 'log' (log boundary-layer profile, speed at 1 m),
             'dryden' (uniform + Dryden gusts), 'log_dryden' (log profile + Dryden gusts)

Wind levels start at 0.5 m/s and rise by 0.5 m/s (1 s ramp); each level is held for --hold s
(walk/stand) or one full turn/lap (turn/circle) until the robot falls. A seed changes the start
leg-joint angles (+-0.02 rad), the start phase of the 0.8 s gait clock and the gust sequence.

Logged per run (runs/suite/):
  logs/<id>.csv.gz      50 Hz: wind (mean, instantaneous, angle to heading), drag (total, robot
                        frame, by group), roll/pitch/lean, heading, position, velocity, drift from
                        the commanded path or spot, CoP/XCoM margins
  parts/<id>.npz        50 Hz drag on every body part: forces (T, parts, 3) + part names
  hf/<id>.npz           500 Hz: foot contact forces, CoP + margin, XCoM margin, COM, both feet,
                        leg joint angles and torques, heading, instantaneous wind
  strides/<id>.csv      every stride: timing, length, width, duty factor, clearance, foot
                        placement vs COM, rhythm breaks
  summary.csv           one row per run incl. fall events (time, onset time, wind speed/angle)
  statue.csv            tip-over validation

    python wind_suite.py                          # everything, parallel
    python wind_suite.py --only walk stand --seeds 3 --workers 8
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

OUT = Path("runs/suite")
WIND_TOWARD_DEG = 90.0               # wind always blows toward +y; it comes FROM world -90 deg
WALK_ANGLES = [0, 45, 90, 135, 180, -135, -90, -45]
STAND_ANGLES = [0, 90, 180, -90]
LEAN_DEG = [-10, 10, 20]             # plus the 0 deg base cases
LEAN_ANGLES = [0, 180, 90]           # into, away from, sideways to the wind
CONDITIONS = {"uniform": dict(profile="uniform"),
              "log": dict(profile="log"),
              "dryden": dict(profile="uniform", gust_model="dryden"),
              "log_dryden": dict(profile="log", gust_model="dryden")}
CLOCK = 0.8
DT = 0.002


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_yaw(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def heading_frame(v, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return c * v[0] + s * v[1], -s * v[0] + c * v[1]


# --------------------------------------------------------------------------- strides from 500 Hz
def _runs(mask, min_run=10):
    idx = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    out = []
    for s, e in zip(idx[::2], idx[1::2]):
        if out and s - out[-1][1] < min_run:
            out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return [(s, e) for s, e in out if e - s >= min_run]


def strides_from_hf(hf, level_of_t, wind_dir, contact_n=15.0):
    """Per-stride gait measures from the 500 Hz arrays (same definitions as gait_analysis.py)."""
    rows = []
    wd = wind_dir[:2]
    t, yaw = hf["t"], hf["yaw"]
    for side, other, sign in (("l", "r", 1.0), ("r", "l", -1.0)):
        F = hf[f"{side}force"]
        z, fx, fy = hf[f"{side}foot_z"], hf[f"{side}foot_x"], hf[f"{side}foot_y"]
        ox, oy = hf[f"{other}foot_x"], hf[f"{other}foot_y"]
        cx, cy = hf["com_x"], hf["com_y"]
        c = _runs(F > contact_n)
        for (s0, e0), (s1, _) in zip(c[:-1], c[1:]):
            lv = level_of_t(t[s1])
            st = (s1 - s0) * DT
            fwd, left = heading_frame((fx[s1] - cx[s1], fy[s1] - cy[s1]), yaw[s1])
            sf, sl = heading_frame((fx[s1] - ox[s1], fy[s1] - oy[s1]), yaw[s1])
            wf, wl = heading_frame(-wd, yaw[s1])
            rows.append(dict(
                foot=side, t=t[s1], level=lv, wind_mean=hf["wind_mean"][s1], wind_ref=hf["wind_ref"][s1],
                wind_from_deg=np.degrees(np.arctan2(wl, wf)), stride_time=st,
                stance_time=(e0 - s0) * DT, swing_time=(s1 - e0) * DT, duty_factor=(e0 - s0) * DT / st,
                stride_length=float(np.hypot(fx[s1] - fx[s0], fy[s1] - fy[s0])), step_length=sf,
                step_width=abs(sl), clearance_cm=100 * float(z[e0:s1].max() - z[s1]) if s1 > e0 else 0.0,
                place_fwd=fwd, place_out=sign * left,
                place_downwind=(fx[s1] - cx[s1]) * wd[0] + (fy[s1] - cy[s1]) * wd[1],
                peak_force=float(F[s0:e0].max()), rhythm_break=bool(abs(st - CLOCK) > 0.05)))
    return pd.DataFrame(rows).sort_values("t").reset_index(drop=True) if rows else pd.DataFrame()


# --------------------------------------------------------------------------- policy cases
def run_case(case):
    import torch
    torch.set_num_threads(1)
    from circle_unitree import UnitreeG1
    from wind_field import WindField, contact_summary

    rng = np.random.default_rng(case["seed"])
    kind = case["kind"]
    speed = 0.5 if kind in ("walk", "circle") else 0.0
    turn = case.get("turn", 0.0)
    g1 = UnitreeG1(speed, turn, case.get("model", "29dof"), case["arms"], np.radians(case.get("waist_deg", 0.0)),
                   case.get("torque", "training"))
    m, d = g1.m, g1.d
    cmd_scale = np.array(g1.cfg["cmd_scale"], dtype=np.float32)
    sh = None
    if case.get("drag", "shielded") == "shielded":
        import shield
        sh = shield.get(case["arms"], case.get("waist_deg", 0.0), build=False, model=case.get("model", "29dof"))
    wind = WindField(m, WIND_TOWARD_DEG, rng=rng, shield=sh, **CONDITIONS[case["condition"]])
    pelvis, floor = m.body("pelvis").id, m.geom("floor").id
    feet = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
    n_leg = g1.n_act
    wind_from_world = np.radians(WIND_TOWARD_DEG + 180)
    turning = kind in ("turn", "circle")

    yaw_target = wrap(wind_from_world - np.radians(case.get("angle", 0.0))) if not turning else 0.0
    d.qpos[3:7] = quat_yaw(yaw_target)
    d.qpos[7:7 + n_leg] += rng.uniform(-0.02, 0.02, n_leg)
    mujoco.mj_forward(m, d)

    def set_cmd(vx, wz):
        g1.cmd = np.array([vx, 0.0, wz], dtype=np.float32) * cmd_scale

    rows, parts, hf = [], [], []
    st = dict(level=0, mean=0.0, prev=0.0, phase="settle", t0=0.0, turned=0.0, last_yaw=yaw_target)
    settle = 2.0 + rng.uniform(0, CLOCK)
    expected_turn = 2 * np.pi / abs(turn) if turning else None
    origin = None          # position and heading when the wind starts (for drift)
    level_spot = None
    fell, fall_t = False, np.nan

    while True:
        t = d.time
        yaw = yaw_of(d.qpos[3:7])
        if turning:
            set_cmd(speed, turn)
        else:
            set_cmd(speed, float(np.clip(1.5 * wrap(yaw_target - yaw), -0.8, 0.8)))
        # ---- wind level schedule
        if st["phase"] == "settle" and t >= settle:
            st.update(phase="ramp", t0=t, prev=0.0, level=1)
            origin = dict(x=d.qpos[0], y=d.qpos[1], yaw=yaw, t=t)
        if st["phase"] == "ramp":
            target = st["level"] * case["step"]
            a = min(1.0, (t - st["t0"]) / 1.0)
            st["mean"] = st["prev"] + a * (target - st["prev"])
            if a >= 1.0:
                st.update(phase="hold", t0=t, turned=0.0, last_yaw=yaw)
                level_spot = (d.qpos[0], d.qpos[1])
        elif st["phase"] == "hold":
            if turning:
                st["turned"] += wrap(yaw - st["last_yaw"])
                st["last_yaw"] = yaw
                done = abs(st["turned"]) >= 2 * np.pi or t - st["t0"] > 3 * expected_turn
            else:
                done = t - st["t0"] >= case["hold"]
            if done:
                if st["level"] * case["step"] >= case["max_wind"]:
                    break
                st.update(phase="ramp", t0=t, prev=st["mean"], level=st["level"] + 1)
        wind.mean = st["mean"]
        lvl_now = st["level"] if st["phase"] == "hold" else -1
        # ---- one control period, 500 Hz log
        for _ in range(g1.decim):
            wind.step_gusts(g1.dt)
            wind.apply(d)
            g1.step()
            lf, rf, copx, copy_, copm, xcm = contact_summary(m, d, floor, feet)
            com = d.subtree_com[pelvis]
            hf.append([d.time, lvl_now, st["mean"], float(np.linalg.norm(wind.vel_ref)), yaw_of(d.qpos[3:7]),
                       lf, rf, copx, copy_, copm, xcm, com[0], com[1], com[2],
                       *d.xpos[feet[0]], *d.xpos[feet[1]],
                       *d.qpos[7:7 + n_leg], *g1.applied_torque(), *g1.requested_torque()])
        # ---- 50 Hz log
        yaw = yaw_of(d.qpos[3:7])
        R = d.xmat[pelvis].reshape(3, 3)
        F = wind.part_forces(d)
        parts.append(F.astype(np.float32))
        tot = F.sum(0)
        grp = {}
        for f, gname in zip(F, wind.part_group):
            grp[gname] = grp.get(gname, 0.0) + float(f @ wind.dir)
        wf_fwd, wf_left = heading_frame(-wind.dir, yaw)
        v_fwd, v_left = heading_frame(d.qvel[0:3], yaw)
        d_fwd, d_left = heading_frame(tot, yaw)
        # drift from the commanded path or spot (since the wind started)
        cross = along = spot = dwn = radial = np.nan
        if origin is not None:
            rx, ry = d.qpos[0] - origin["x"], d.qpos[1] - origin["y"]
            dwn = rx * wind.dir[0] + ry * wind.dir[1]
            spot = float(np.hypot(rx, ry))
            if kind == "walk":       # commanded path: straight line along the target heading
                pa, pc = heading_frame((rx, ry), yaw_target)
                along, cross = pa - speed * (d.time - origin["t"]), pc
            if kind == "circle":     # commanded circle: centre to the turn side of the start pose
                r0 = speed / abs(turn)
                side = np.sign(turn)
                cx0 = origin["x"] - side * r0 * np.sin(origin["yaw"])
                cy0 = origin["y"] + side * r0 * np.cos(origin["yaw"])
                radial = float(np.hypot(d.qpos[0] - cx0, d.qpos[1] - cy0) - r0)
        lspot = float(np.hypot(d.qpos[0] - level_spot[0], d.qpos[1] - level_spot[1])) if level_spot and lvl_now > 0 else np.nan
        rows.append(dict(
            t=d.time, phase=st["phase"], level=lvl_now, wind_mean=st["mean"],
            wind_ref=float(np.linalg.norm(wind.vel_ref)), wind_from_deg=np.degrees(np.arctan2(wf_left, wf_fwd)),
            heading_deg=np.degrees(yaw), heading_err_deg=np.degrees(wrap(yaw_target - yaw)) if not turning else np.nan,
            turned_deg=np.degrees(st["turned"]) if st["phase"] == "hold" else np.nan,
            x=d.qpos[0], y=d.qpos[1], height=d.qpos[2], vx=d.qvel[0], vy=d.qvel[1],
            v_fwd=v_fwd, v_left=v_left, yaw_rate=d.qvel[5],
            roll_deg=np.degrees(np.arctan2(R[2, 1], R[2, 2])), pitch_deg=np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1))),
            lean_deg=np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))),
            lean_downwind_deg=np.degrees(np.arcsin(np.clip(R[:, 2] @ wind.dir, -1, 1))),
            drag_along=float(tot @ wind.dir), drag_x=tot[0], drag_y=tot[1], drag_z=tot[2],
            drag_fwd=d_fwd, drag_left=d_left,
            drag_legs=grp.get("legs", 0.0), drag_arms=grp.get("arms", 0.0), drag_torso_head=grp.get("torso+head", 0.0),
            drift_downwind=dwn, drift_from_start=spot, drift_in_level=lspot,
            path_cross_err=cross, path_along_err=along, circle_radial_err=radial,
            cop_margin=hf[-1][9], xcom_margin=hf[-1][10],
        ))
        if g1.fallen():
            fell, fall_t = True, d.time
            break
        if d.time > 1500:
            break

    # ---- save
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "logs" / f"{case['id']}.csv.gz", index=False)
    pnames = [f"{m.body(b).name}/{m.mesh(m.geom_dataid[g]).name if g >= 0 else 'body'}" for b, g in wind.parts]
    np.savez_compressed(OUT / "parts" / f"{case['id']}.npz", t=df.t.values.astype(np.float32),
                        forces=np.stack(parts), names=np.array(pnames), groups=np.array(wind.part_group))
    leg = [m.joint(m.actuator_trnid[i, 0]).name.replace("_joint", "") for i in range(n_leg)]
    cols = (["t", "level", "wind_mean", "wind_ref", "yaw", "lforce", "rforce", "cop_x", "cop_y", "cop_margin",
             "xcom_margin", "com_x", "com_y", "com_z", "lfoot_x", "lfoot_y", "lfoot_z", "rfoot_x", "rfoot_y",
             "rfoot_z"] + [f"q_{n}" for n in leg] + [f"tau_{n}" for n in leg] + [f"treq_{n}" for n in leg])
    H = np.asarray(hf, dtype=np.float64)
    hfd = {c: H[:, i].astype(np.float32 if c not in ("t",) else np.float64) for i, c in enumerate(cols)}
    np.savez_compressed(OUT / "hf" / f"{case['id']}.npz", **hfd)
    levels = df[["t", "level"]].values
    level_of_t = lambda tt: int(levels[min(np.searchsorted(levels[:, 0], tt), len(levels) - 1), 1])
    sdf = strides_from_hf(hfd, level_of_t, wind.dir)
    sdf.to_csv(OUT / "strides" / f"{case['id']}.csv", index=False)

    # ---- events and summary
    hold = df[df.level > 0]
    last_level = int(hold.level.max()) if len(hold) else 0
    onset = df[(df.t >= (hold.t.min() if len(hold) else 0)) & (df.lean_deg > 20)]
    o = onset.iloc[0] if fell and len(onset) else None
    summary = dict(case)
    summary.update(
        fell=fell, fall_time=fall_t, fall_level_speed=last_level * case["step"] if fell and last_level else np.nan,
        fall_mean_wind=df.wind_mean.iloc[-1] if fell else np.nan,
        last_completed_speed=(last_level - (1 if fell else 0)) * case["step"],
        onset_time=o.t if o is not None else np.nan, onset_wind_mean=o.wind_mean if o is not None else np.nan,
        onset_wind_ref=o.wind_ref if o is not None else np.nan,
        fall_onset_from_deg=o.wind_from_deg if o is not None else np.nan,
        strides=len(sdf), rhythm_breaks=int(sdf.rhythm_break.sum()) if len(sdf) else 0,
        **saturation_summary(H, cols, leg, g1.torque_limit),
        sim_time=d.time,
    )
    return summary


def saturation_summary(H, cols, leg, limit):
    """Share of 500 Hz samples (in wind levels) where each leg joint's requested torque exceeded its
    limit, overall and in the level before the fatal one, plus the peak requested torque."""
    lvl = H[:, cols.index("level")]
    hold = lvl > 0
    last = lvl[hold].max() if hold.any() else -1
    pre = lvl == last - 1
    out = {}
    for k, n in enumerate(leg):
        req = np.abs(H[:, cols.index(f"treq_{n}")])
        sat = req > limit[k] + 1e-6
        out[f"sat_{n}"] = float(sat[hold].mean()) if hold.any() else np.nan
        out[f"sat_pre_{n}"] = float(sat[pre].mean()) if pre.any() else np.nan
        out[f"treq_peak_{n}"] = float(req[hold].max()) if hold.any() else np.nan
    return out


# --------------------------------------------------------------------------- statue validation
def statue_validation(arms="down", ramp=0.1, drag="shielded"):
    """Rigid robot standing on its feet in a slowly rising uniform wind, from 4 directions.

    Reports the simulated tip-over speed (lean grows 5 deg past its settled value) and two hand
    calculations of the tipping speed (moment balance about the downwind edge of the support
    polygon, F h = m g d):
      * model moment  the simulator's own drag moment at the standing pose (checks statics);
      * textbook      1/2 rho Cd A h v^2 with the robot's silhouette area A and centroid height h
                      (mesh triangles projected along the wind), Cd = 1.0-1.3 (independent check).
    """
    import torch
    torch.set_num_threads(1)
    import yaml
    from circle_unitree import CONFIG, G1_DIR, lock_joint, upper_pose
    from wind import AIR_DENSITY, enable_shape_drag
    from wind_field import WindField, _hull

    cfg = yaml.safe_load(CONFIG.read_text())
    pose = upper_pose(arms)
    leg_names = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch",
                 "left_ankle_roll", "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
                 "right_ankle_pitch", "right_ankle_roll"]
    pose.update({f"{n}_joint": a for n, a in zip(leg_names, cfg["default_angles"])})

    def build():
        spec = mujoco.MjSpec.from_file(str(G1_DIR / "g1_29dof.xml"))
        for act in list(spec.actuators):
            spec.delete(act)
        for j in list(spec.joints):
            if j.name in pose:
                lock_joint(spec, j, pose[j.name])
        enable_shape_drag(spec)
        return spec.compile()

    rows = []
    for rel in STAND_ANGLES:
        m = build()
        d = mujoco.MjData(m)
        floor = m.geom("floor").id
        yaw = wrap(np.radians(WIND_TOWARD_DEG + 180) - np.radians(rel))
        d.qpos[3:7] = quat_yaw(yaw)
        d.qpos[2] = 0.80                           # drop from just above the floor and settle 3 s
        for _ in range(1500):
            mujoco.mj_step(m, d)
        lean0 = np.degrees(np.arccos(np.clip(d.xmat[1][8], -1, 1)))
        mass = float(m.body_subtreemass[1])
        pts = []
        cf = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if floor in (c.geom1, c.geom2):
                mujoco.mj_contactForce(m, d, i, cf)
                if cf[0] > 0.5:
                    pts.append(c.pos[:2].copy())
        hull = _hull(np.array(pts))
        com = d.subtree_com[1].copy()
        wdir = np.array([np.cos(np.radians(WIND_TOWARD_DEG)), np.sin(np.radians(WIND_TOWARD_DEG))])
        best = None
        for i in range(len(hull)):
            a, b = hull[i], hull[(i + 1) % len(hull)]
            e = b - a
            M = np.array([wdir, -e]).T
            if abs(np.linalg.det(M)) < 1e-9:
                continue
            s, u = np.linalg.solve(M, a - com[:2])
            if s > 0 and 0 <= u <= 1:
                best = (a, b)
        a, b = best
        e = (b - a) / np.linalg.norm(b - a)
        n_out = np.array([e[1], -e[0]])
        lever = float(np.dot(a - com[:2], n_out))
        axis = np.array([e[0], e[1], 0.0])
        if np.dot(np.cross(axis, [0, 0, 1])[:2], n_out) < 0:
            axis = -axis
        sh = None
        if drag == "shielded":
            import shield
            sh = shield.get(arms, 0.0, build=False)
        w = WindField(m, WIND_TOWARD_DEG, "uniform", shield=sh)
        w.mean = 10.0
        w.step_gusts(0.002)
        w.apply(d)
        total, F = w._isolate(d, lambda i, bb, gg: w.vel_ref)
        Fw = total[0:3]
        tau_world = d.xmat[1].reshape(3, 3) @ total[3:6]
        arm = d.xpos[1] - np.array([a[0], a[1], 0.0])
        M10 = float(np.dot(tau_world + np.cross(arm, Fw), axis))
        weight_moment = mass * 9.81 * lever
        v_model = 10.0 * np.sqrt(weight_moment / M10)
        A, h = silhouette(m, d, wdir)
        v_tb = [np.sqrt(weight_moment / (0.5 * AIR_DENSITY * cd * A * h)) for cd in (1.3, 1.0)]
        w.mean = 0.0
        t0 = d.time
        tip = None
        while d.time - t0 < 400:
            w.mean = (d.time - t0) * ramp
            w.step_gusts(m.opt.timestep)
            w.apply(d)
            mujoco.mj_step(m, d)
            lean = np.degrees(np.arccos(np.clip(d.xmat[1][8], -1, 1)))
            if lean - lean0 > 5:
                tip = w.mean
                break
        drag10 = float(Fw @ np.r_[wdir, 0])
        rows.append(dict(wind_from_deg=rel, mass=mass, lever_m=lever, contact_points=len(pts),
                         drag_10ms_N=drag10, moment_10ms_Nm=M10, push_height_m=M10 / drag10,
                         silhouette_area_m2=A, silhouette_centroid_m=h,
                         CdA_model_m2=drag10 / (0.5 * AIR_DENSITY * 100),
                         v_tip_sim=tip, v_tip_model_moment=v_model, v_tip_textbook_lo=v_tb[0],
                         v_tip_textbook_hi=v_tb[1]))
    return pd.DataFrame(rows)


def silhouette(m, d, wdir, res=0.002):
    """Projected (frontal) area and centroid height of the robot seen from upwind: every triangle
    of every drag mesh projected onto the plane perpendicular to the wind and rasterised."""
    from PIL import Image, ImageDraw
    side = np.array([-wdir[1], wdir[0], 0.0])
    polys = []
    for g in range(m.ngeom):
        if m.geom_fluid[g, 0] <= 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        V = m.mesh_vert[v0:v0 + nv] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        uv = np.c_[V @ side, V[:, 2]]
        polys.append(uv[m.mesh_face[f0:f0 + nf]])
    tri = np.concatenate(polys)
    lo = tri.reshape(-1, 2).min(0) - 0.01
    hi = tri.reshape(-1, 2).max(0) + 0.01
    W, H = (np.ceil((hi - lo) / res)).astype(int)
    img = Image.new("L", (int(W), int(H)), 0)
    draw = ImageDraw.Draw(img)
    pix = (tri - lo) / res
    pix[..., 1] = H - pix[..., 1]
    for t in pix:
        draw.polygon([tuple(p) for p in t], fill=1)
    mask = np.asarray(img, dtype=bool)
    area = mask.sum() * res * res
    rows = np.nonzero(mask)[0]
    z = lo[1] + (H - rows - 0.5) * res
    return float(area), float(z.mean())


# --------------------------------------------------------------------------- driver
def make_cases(args):
    cases = []
    seeds = range(args.seeds)
    common = dict(arms=args.arms, step=args.step, hold=args.hold, max_wind=args.max_wind, drag=args.drag,
                  torque=args.torque, model="29dof")

    def add(**kw):
        for s in seeds:
            c = {**common, **kw, "seed": s}
            if "dryden" in c["condition"]:
                c["hold"] = max(c["hold"], args.gust_hold)   # gusts need longer exposure per level
            cases.append(c)

    if "stand" in args.only:
        for cond in CONDITIONS:
            for ang in STAND_ANGLES:
                add(kind="stand", condition=cond, angle=ang, waist_deg=0)
    if "turn" in args.only:
        for turn in (0.5, -0.5):
            add(kind="turn", condition="uniform", turn=turn)
    if "walk" in args.only:
        for cond in CONDITIONS:
            for ang in WALK_ANGLES:
                add(kind="walk", condition=cond, angle=ang, waist_deg=0)
    if "circle" in args.only:
        for turn in (0.5, -0.5):
            add(kind="circle", condition="uniform", turn=turn)
    if "lean" in args.only:
        for kind in ("stand", "walk"):
            for wdeg in LEAN_DEG:
                for ang in LEAN_ANGLES:
                    add(kind=kind, condition="uniform", angle=ang, waist_deg=wdeg)
    if "model12" in args.only:                   # same cases with Unitree's 12-joint training model
        for cond in ("uniform", "dryden"):
            for ang in (0, 90, 180, -90):
                add(kind="walk", condition=cond, angle=ang, waist_deg=0, model="12dof")
            for ang in (90, -90):
                add(kind="stand", condition=cond, angle=ang, waist_deg=0, model="12dof")
        for turn in (0.5, -0.5):
            add(kind="circle", condition="uniform", turn=turn, model="12dof")
    if "bent" in args.only:                      # walk / stand with the training model's arm pose (arms bent)
        for cond in ("uniform", "dryden"):
            for ang in WALK_ANGLES:
                add(kind="walk", condition=cond, angle=ang, waist_deg=0, arms="bent")
            for ang in STAND_ANGLES:
                add(kind="stand", condition=cond, angle=ang, waist_deg=0, arms="bent")
    if "arms" in args.only:                      # circles with the other arm poses (Sections 1-2 protocol)
        for arms in ("bent", "out", "up"):
            for turn in (0.5, -0.5):
                add(kind="circle", condition="uniform", turn=turn, arms=arms)
    for c in cases:
        if c["kind"] in ("turn", "circle"):
            tag = f"{c['kind']}_{c['condition']}_{'ccw' if c['turn'] > 0 else 'cw'}"
        else:
            tag = f"{c['kind']}_{c['condition']}_a{c['angle']:+d}_w{c['waist_deg']:+d}"
        if c["arms"] != "down" and c.get("model", "29dof") == "29dof":
            tag += f"_{c['arms']}"
        if c.get("model", "29dof") != "29dof":
            tag += "_m12"
        c["id"] = f"{tag}_s{c['seed']}"
    return cases


def main():
    global OUT
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="+",
                   default=["statue", "stand", "turn", "walk", "circle", "lean", "arms", "bent", "model12"])
    p.add_argument("--torque", default="training", choices=["training", "g1_29dof"],
                   help="leg torque limits (circle_unitree.TORQUE_LIMITS): training = 12-joint model / rev 1.0")
    p.add_argument("--drag", default="shielded", choices=["shielded", "raw"],
                   help="shielded = per-part shielding + calibration (shield.py); raw = full drag on every part")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--arms", default="down")
    p.add_argument("--step", type=float, default=0.5)
    p.add_argument("--hold", type=float, default=8.0, help="seconds per wind level (walk/stand)")
    p.add_argument("--gust-hold", type=float, default=20.0,
                   help="seconds per wind level with Dryden gusts (gust time scales are 2-6 s)")
    p.add_argument("--max-wind", type=float, default=30.0)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()
    OUT = Path(args.out)
    for sub in ("logs", "parts", "hf", "strides"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    cases = make_cases(args)
    if args.drag == "shielded":                  # build shielding tables up front (rendering, main process)
        import json
        import shield
        info = {}
        for mdl, arms, wd in sorted({(c.get("model", "29dof"), c["arms"], float(c.get("waist_deg", 0.0))) for c in cases}
                                    | {("29dof", args.arms, 0.0)}):
            t = shield.get(arms, wd, model=mdl)
            info["12dof" if mdl == "12dof" else f"{arms}_w{wd:+.0f}"] = dict(scale=float(t["scale"]), cd_target=float(t["cd_target"]),
                                              cd_raw=dict(zip(map(int, t["angles"]), map(float, t["cd_raw"]))),
                                              cd_final=dict(zip(map(int, t["angles"]),
                                                                map(float, t["cd_shielded"] * t["scale"]))),
                                              silhouette_m2=dict(zip(map(int, t["angles"]), map(float, t["silhouette_m2"]))))
            print(f"shield table {mdl} {arms} waist {wd:+.0f}: scale {t['scale']:.3f}", flush=True)
        (OUT / "drag_model.json").write_text(json.dumps(dict(drag="shielded", torque=args.torque, tables=info), indent=1))

    if "statue" in args.only:
        sv = statue_validation(args.arms, drag=args.drag)
        sv.to_csv(OUT / "statue.csv", index=False)
        with pd.option_context("display.width", 200, "display.precision", 2):
            print(sv.to_string(index=False))

    if not cases:
        return
    t0 = time.time()
    print(f"{len(cases)} runs on {args.workers} workers", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(OUT),)) as ex:
        futs = {ex.submit(run_case, c): c for c in cases}
        for i, fut in enumerate(as_completed(futs), 1):
            c = futs[fut]
            try:
                r = fut.result()
                results.append(r)
                print(f"[{i}/{len(cases)}] {c['id']}: fell at {r['fall_level_speed']} m/s "
                      f"({time.time() - t0:.0f} s)", flush=True)
            except Exception as e:
                print(f"[{i}/{len(cases)}] {c['id']}: ERROR {e!r}", flush=True)
                results.append(dict(c, error=repr(e)))
            if i % 10 == 0 or i == len(cases):
                pd.DataFrame(results).to_csv(OUT / "summary.csv", index=False)
    print(f"done in {time.time() - t0:.0f} s -> {OUT / 'summary.csv'}")


def _init_worker(out):
    global OUT
    OUT = Path(out)


if __name__ == "__main__":
    main()

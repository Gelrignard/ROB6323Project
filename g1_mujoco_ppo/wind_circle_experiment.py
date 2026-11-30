"""Circle-in-the-wind experiment for the Unitree G1 (pretrained walking policy).

The robot walks circles in a steady, horizontal, fixed-direction wind. Each lap is one
full 360 deg turn at a CONSTANT wind speed; between laps the wind is raised by --step m/s
(smoothly, over --ramp seconds, not counted as part of a lap). This repeats until the
robot falls. Because the robot turns through every heading on every lap, the data show
how the wind's angle relative to the robot affects drag, lean and walking.

Angle convention (wind_from_deg): where the wind comes FROM, relative to the robot's
heading. 0 = headwind (from the front), +90 = from its left, -90 = from its right,
+/-180 = tailwind (from behind).

    python wind_circle_experiment.py                  # arms down, 0.5 m/s steps
    python wind_circle_experiment.py --arms all       # all four arm poses + comparison
    python wind_circle_experiment.py --view           # watch it live in the viewer

Outputs (per arm pose, in runs/wind_circle/<arms>/):
    samples.csv   every control step (50 Hz): wind, heading, drag (total, per group,
                  robot frame), lean, velocities, foot contacts, ...
    gait_500hz.csv.gz  every physics step (500 Hz): foot contact forces, foot + COM
                  positions, leg joint angles and torques (analysed by gait_analysis.py)
    laps.csv      one row per lap: wind speed, lap time, drag/lean stats, path radius/drift
    *.png         plots (see make_plots)
"""
import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import pandas as pd

from g1_wind.circle_unitree import ARM_POSES, UnitreeG1
from g1_wind.wind import WindRamp, beaufort

SAMPLE_COLS = None  # filled on first sample


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def to_heading(v, yaw):
    """World-frame horizontal vector -> (forward, left) in the robot's heading frame."""
    c, s = np.cos(yaw), np.sin(yaw)
    return c * v[0] + s * v[1], -s * v[0] + c * v[1]


def foot_contacts(m, d, foot_ids, floor_id):
    c = [False, False]
    for con in d.contact[: d.ncon]:
        if floor_id in (con.geom1, con.geom2):
            other = con.geom2 if con.geom1 == floor_id else con.geom1
            b = m.geom_bodyid[other]
            for i, f in enumerate(foot_ids):
                if b == f:
                    c[i] = True
    return c


def run(arms, args, viewer_mode=False):
    g1 = UnitreeG1(args.speed, args.turn, "29dof", arms)
    m, d = g1.m, g1.d
    wind = WindRamp(m, args.wind_dir, 0.0)
    pelvis = m.body("pelvis").id
    foot_ids = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
    floor_id = m.geom("floor").id
    ctrl_dt = g1.dt * g1.decim
    expected_lap = 2 * np.pi / abs(args.turn)

    samples, laps, gait = [], [], []
    state = {"phase": "settle", "lap": 0, "target": args.start, "prev": args.start,
             "phase_t0": 0.0, "yaw_acc": 0.0, "last_yaw": None, "fell": False}
    wind.set_speed(args.start)
    leg_names = [m.joint(m.actuator_trnid[i, 0]).name.replace("_joint", "") for i in range(m.nu)]
    cforce = np.zeros(6)

    def record_gait():
        """Gait signals at the physics rate (500 Hz): foot contact forces, foot and COM
        positions, leg joint angles and torques."""
        fz = [0.0, 0.0]
        for i in range(d.ncon):
            con = d.contact[i]
            if floor_id not in (con.geom1, con.geom2):
                continue
            other = con.geom2 if con.geom1 == floor_id else con.geom1
            b = m.geom_bodyid[other]
            for k, f in enumerate(foot_ids):
                if b == f:
                    mujoco.mj_contactForce(m, d, i, cforce)
                    fz[k] += cforce[0]  # normal force
        lf, rf = d.xpos[foot_ids[0]], d.xpos[foot_ids[1]]
        com = d.subtree_com[pelvis]
        row = [d.time, state["lap"] if state["phase"] == "lap" else -1, wind.speed, yaw_of(d.qpos[3:7]),
               g1.counter, com[0], com[1], com[2], lf[0], lf[1], lf[2], rf[0], rf[1], rf[2], fz[0], fz[1]]
        row += list(d.qpos[7:7 + m.nu]) + list(d.actuator_force[: m.nu])
        gait.append(row)

    gait_cols = (["t", "lap", "wind_speed", "yaw", "counter", "com_x", "com_y", "com_z",
                  "lfoot_x", "lfoot_y", "lfoot_z", "rfoot_x", "rfoot_y", "rfoot_z", "lforce", "rforce"]
                 + [f"q_{n}" for n in leg_names] + [f"tau_{n}" for n in leg_names])

    def control_step():
        for _ in range(g1.decim):
            g1.step()
            record_gait()
        t = d.time
        st = state
        # ---- phase machine: settle -> lap -> ramp -> lap -> ...
        if st["phase"] == "settle" and t - st["phase_t0"] >= args.settle:
            st.update(phase="lap", phase_t0=t, yaw_acc=0.0, last_yaw=yaw_of(d.qpos[3:7]))
        elif st["phase"] == "ramp":
            a = min(1.0, (t - st["phase_t0"]) / args.ramp)
            wind.set_speed(st["prev"] + a * (st["target"] - st["prev"]))
            if a >= 1.0:
                st.update(phase="lap", phase_t0=t, yaw_acc=0.0, last_yaw=yaw_of(d.qpos[3:7]))

        # ---- measurements
        yaw = yaw_of(d.qpos[3:7])
        if st["phase"] == "lap":
            dy = (yaw - st["last_yaw"] + np.pi) % (2 * np.pi) - np.pi
            st["yaw_acc"] += dy
            st["last_yaw"] = yaw
        R = d.xmat[pelvis].reshape(3, 3)
        forces = wind.part_forces(d)
        total = forces.sum(0)
        groups = wind.group_totals(forces)
        w_from = -wind.dir
        wf_fwd, wf_left = to_heading(w_from, yaw)
        drag_fwd, drag_left = to_heading(total, yaw)
        v_fwd, v_left = to_heading(d.qvel[0:3], yaw)
        zaxis = R[:, 2]
        cl, cr = foot_contacts(m, d, foot_ids, floor_id)
        row = dict(
            t=t, phase=st["phase"], lap=st["lap"] if st["phase"] == "lap" else -1,
            wind_speed=wind.speed, wind_from_deg=np.degrees(np.arctan2(wf_left, wf_fwd)),
            heading_deg=np.degrees(yaw), turned_deg=np.degrees(st["yaw_acc"]) if st["phase"] == "lap" else np.nan,
            x=d.qpos[0], y=d.qpos[1], height=d.qpos[2],
            drag_along_wind=float(total @ wind.dir), drag_x=total[0], drag_y=total[1], drag_z=total[2],
            drag_fwd=drag_fwd, drag_left=drag_left,
            drag_legs=groups.get("legs", 0.0), drag_arms=groups.get("arms", 0.0),
            drag_torso_head=groups.get("torso+head", 0.0),
            lean_deg=np.degrees(np.arccos(np.clip(zaxis[2], -1, 1))),
            lean_downwind_deg=np.degrees(np.arcsin(np.clip(zaxis @ wind.dir, -1, 1))),
            roll_deg=np.degrees(np.arctan2(R[2, 1], R[2, 2])), pitch_deg=np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1))),
            v_fwd=v_fwd, v_left=v_left, yaw_rate=d.qvel[5],
            cmd_speed=args.speed, cmd_turn=args.turn, contact_left=cl, contact_right=cr,
        )
        samples.append(row)

        # ---- end of lap / fall
        if g1.fallen():
            st["fell"] = True
            return False
        if st["phase"] == "lap":
            done = abs(st["yaw_acc"]) >= 2 * np.pi
            stuck = t - st["phase_t0"] > args.lap_timeout * expected_lap
            if done or stuck:
                laps.append(dict(lap=st["lap"], wind_speed=st["target"], completed=bool(done),
                                 lap_time=t - st["phase_t0"]))
                print(f"  [{arms}] lap {st['lap']:2d} at {st['target']:4.1f} m/s ({beaufort(st['target'])}): "
                      f"{'done' if done else 'NOT completed (could not turn)'} in {t - st['phase_t0']:.1f} s")
                nxt = round(st["target"] + args.step, 6)
                if nxt > args.max_wind:
                    return False
                st.update(phase="ramp", phase_t0=t, prev=st["target"], target=nxt, lap=st["lap"] + 1)
        return True

    if viewer_mode:
        from mujoco import viewer as mj_viewer
        with mj_viewer.launch_passive(m, d) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = pelvis
            viewer.cam.distance, viewer.cam.elevation = 4.0, -30
            alive = True
            while viewer.is_running() and alive:
                t0 = time.time()
                alive = control_step()
                r = samples[-1]
                wind.draw(viewer, d, pelvis, wind.part_forces(d))
                text = [f"arms {arms}   {state['phase']}  lap {state['lap']}",
                        f"wind {r['wind_speed']:5.1f} m/s ({beaufort(r['wind_speed'])})",
                        f"wind from {r['wind_from_deg']:+5.0f} deg (0 = head, 180 = tail)",
                        f"turned {0 if np.isnan(r['turned_deg']) else r['turned_deg']:5.0f} / 360 deg",
                        f"drag {r['drag_along_wind']:5.1f} N   lean {r['lean_deg']:4.1f} deg"]
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                  "\n".join(text), None))
                viewer.sync()
                time.sleep(max(0.0, ctrl_dt - (time.time() - t0)))
            if not alive:
                time.sleep(2.0)
    else:
        while control_step():
            pass

    df = pd.DataFrame(samples)
    lap_df = summarize_laps(df, pd.DataFrame(laps), state, arms)
    gait_df = pd.DataFrame(gait, columns=gait_cols)
    gait_df.attrs["wind_dir"] = wind.dir.copy()
    return df, lap_df, gait_df


def summarize_laps(df, laps, state, arms):
    rows = []
    centers = []
    for _, L in laps.iterrows():
        s = df[df.lap == L.lap]
        xy = s[["x", "y"]].to_numpy()
        # Least-squares circle fit (Kasa) -> radius and center of this lap's path.
        A = np.c_[2 * xy, np.ones(len(xy))]
        b = (xy ** 2).sum(1)
        cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
        radius = np.sqrt(c + cx ** 2 + cy ** 2)
        centers.append((cx, cy))
        rows.append(dict(
            lap=int(L.lap), wind_speed=L.wind_speed, completed=L.completed, lap_time=L.lap_time,
            drag_mean=s.drag_along_wind.mean(), drag_max=s.drag_along_wind.max(), drag_min=s.drag_along_wind.min(),
            drag_max_from_deg=s.wind_from_deg.iloc[s.drag_along_wind.values.argmax()],
            lean_mean=s.lean_deg.mean(), lean_max=s.lean_deg.max(),
            lean_max_from_deg=s.wind_from_deg.iloc[s.lean_deg.values.argmax()],
            v_fwd_mean=s.v_fwd.mean(), v_fwd_min=s.v_fwd.min(), yaw_rate_mean=s.yaw_rate.mean(),
            circle_radius=radius, circle_cx=cx, circle_cy=cy,
        ))
    lap_df = pd.DataFrame(rows)
    if len(lap_df):
        lap_df["center_drift_per_lap"] = np.r_[np.nan, np.hypot(*np.diff(np.array(centers), axis=0).T)]
    fall = None
    if state["fell"]:
        last = df[df.lap == state["lap"]] if state["phase"] == "lap" else df[df.t >= df.t.iloc[-1] - 2]
        onset = last[last.lean_deg > 20]
        r = onset.iloc[0] if len(onset) else df.iloc[-1]
        fall = dict(wind_speed=r.wind_speed, wind_from_deg=r.wind_from_deg, t=r.t, lap=state["lap"],
                    turned_deg=r.turned_deg)
        print(f"  [{arms}] FELL during lap {state['lap']} at {r.wind_speed:.1f} m/s, wind from "
              f"{r.wind_from_deg:+.0f} deg (lean passed 20 deg after turning {np.nan_to_num(r.turned_deg):.0f} deg)")
    lap_df.attrs["fall"] = fall
    return lap_df


# --------------------------------------------------------------------------- plots
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE_RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95",
             "#104281", "#0d366b"]  # sequential blue, light -> dark (steps 250..700)
POSE_COLORS = {"down": "#2a78d6", "bent": "#eb6834", "out": "#1baf7a", "up": "#eda100"}  # categorical, fixed order


def _style(plt):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titlecolor": INK,
        "axes.titleweight": "bold", "lines.linewidth": 2, "legend.frameon": False, "text.color": INK,
    })


def make_plots(df, laps, arms, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    _style(plt)
    cmap = LinearSegmentedColormap.from_list("wind", BLUE_RAMP)
    vmax = max(df.wind_speed.max(), 1.0)
    norm = Normalize(0, vmax)
    full_laps = set(laps.lap[laps.completed]) if len(laps) else set()
    fall = laps.attrs.get("fall")
    bins = np.arange(-180, 181, 15)
    centers = (bins[:-1] + bins[1:]) / 2
    lap_s = df[df.lap >= 0]

    # 1. How each quantity depends on the wind angle, one line per lap (= per wind speed).
    panels = [("drag_along_wind", "Drag along the wind (N)"),
              ("lean_deg", "Lean from vertical (deg)"),
              ("v_fwd", "Forward walking speed (m/s)"),
              ("v_left", "Sideways drift speed, + = left (m/s)")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, constrained_layout=True)
    for ax, (col, title) in zip(axes.flat, panels):
        for lap, s in lap_s.groupby("lap"):
            idx = np.digitize(s.wind_from_deg, bins) - 1
            mean = pd.Series(s[col].values).groupby(idx).mean().reindex(range(len(centers)))
            ax.plot(centers, mean.values, color=cmap(norm(s.wind_speed.iloc[0])), lw=1.6,
                    ls="-" if lap in full_laps else "--")
        if col == "v_fwd":
            ax.axhline(df.cmd_speed.iloc[0], color=INK2, lw=1, ls="--")
            ax.annotate("commanded", (178, df.cmd_speed.iloc[0]), ha="right", va="bottom", color=INK2, fontsize=9)
        ax.set_title(title, loc="left")
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_xticklabels(["-180\ntail", "-90\nfrom right", "0\nhead", "90\nfrom left", "180\ntail"])
    for ax in axes[1]:
        ax.set_xlabel("Wind comes from (deg, relative to robot heading)")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=axes, shrink=0.6, label="Wind speed for the lap (m/s)")
    fig.suptitle(f"G1 walking circles in wind - arms {arms}: effect of wind direction\n"
                 "one line per lap, binned every 15 deg; dashed = partial lap (fell or could not turn)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.savefig(out / "by_wind_angle.png", dpi=130)
    plt.close(fig)

    # 2. Drag split by body group vs wind angle, at the strongest completed lap.
    if len(laps):
        top = laps[laps.completed].iloc[-1] if laps.completed.any() else laps.iloc[-1]
        s = lap_s[lap_s.lap == top.lap]
        idx = np.digitize(s.wind_from_deg, bins) - 1
        fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
        for col, label, color in [("drag_legs", "legs", "#2a78d6"), ("drag_torso_head", "torso + head", "#eb6834"),
                                  ("drag_arms", "arms", "#1baf7a")]:
            mean = pd.Series(s[col].values).groupby(idx).mean().reindex(range(len(centers)))
            ax.plot(centers, mean.values, color=color, label=label)
            ax.annotate(label, (centers[-1], mean.values[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", color=INK2, fontsize=9)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_xticklabels(["-180 tail", "-90 right", "0 head", "90 left", "180 tail"])
        ax.set_xlabel("Wind comes from (deg, relative to robot heading)")
        ax.set_title(f"Drag along the wind by body part - lap at {top.wind_speed:.1f} m/s, arms {arms} (N)", loc="left")
        ax.legend(loc="upper left")
        fig.savefig(out / "drag_by_part.png", dpi=130)
        plt.close(fig)

    # 3. Paths in wind-aligned coordinates: horizontal = distance downwind, vertical = crosswind.
    wd = np.array([np.cos(np.radians(args_wind_dir[0])), np.sin(np.radians(args_wind_dir[0]))])
    cw = np.array([-wd[1], wd[0]])
    dn = lambda s: s.x * wd[0] + s.y * wd[1]
    cr = lambda s: s.x * cw[0] + s.y * cw[1]
    span_d = max(dn(df).max() - dn(df).min(), 1.0)
    span_c = max(cr(df).max() - cr(df).min(), 1.0)
    width = 13
    height = float(np.clip(width * span_c / span_d + 1.5, 3.5, 10))
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    for lap, s in lap_s.groupby("lap"):
        ax.plot(dn(s), cr(s), color=cmap(norm(s.wind_speed.iloc[0])), lw=1.2, ls="-" if lap in full_laps else "--")
    if fall:
        last = df.iloc[-1]
        ax.plot(dn(last), cr(last), marker="X", ms=11, color="#e34948", mec=SURFACE, mew=2, ls="none")
        ax.annotate(f"fell at {fall['wind_speed']:.1f} m/s", (dn(last), cr(last)), xytext=(0, 10),
                    textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Distance downwind (m)  - wind blows left to right ->")
    ax.set_ylabel("Crosswind (m)")
    ax.set_title(f"Walking path - arms {arms}: one circle per wind speed, blown downwind as the wind rises",
                 loc="left")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.8, label="Wind speed (m/s)")
    fig.savefig(out / "paths.png", dpi=130)
    plt.close(fig)

    # 4. Per-lap summary vs wind speed (separate panels: different units).
    if len(laps):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
        ax = axes[0]
        ax.fill_between(laps.wind_speed, laps.drag_min, laps.drag_max, color="#b7d3f6", lw=0)
        ax.plot(laps.wind_speed, laps.drag_mean, color="#2a78d6")
        ax.set_title("Drag along the wind per lap (N)\nline = mean, band = min-max over headings", loc="left")
        ax = axes[1]
        ax.plot(laps.wind_speed, laps.lean_max, color="#2a78d6", label="max")
        ax.plot(laps.wind_speed, laps.lean_mean, color="#eb6834", label="mean")
        ax.annotate("max", (laps.wind_speed.iloc[-1], laps.lean_max.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", color=INK2, fontsize=9)
        ax.annotate("mean", (laps.wind_speed.iloc[-1], laps.lean_mean.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", color=INK2, fontsize=9)
        ax.legend(loc="upper left")
        ax.set_title("Lean from vertical per lap (deg)", loc="left")
        ax = axes[2]
        ax.plot(laps.wind_speed, laps.center_drift_per_lap, color="#2a78d6", marker="o", ms=4)
        ax.set_title("Circle drift per lap (m)\nhow far the circle's center moved", loc="left")
        for ax in axes:
            ax.set_xlabel("Wind speed (m/s)")
            if fall:
                ax.axvline(fall["wind_speed"], color="#e34948", lw=1, ls="--")
        axes[0].annotate("fell", (fall["wind_speed"], axes[0].get_ylim()[1]), xytext=(-4, -12),
                         textcoords="offset points", ha="right", color=INK2, fontsize=9) if fall else None
        fig.savefig(out / "per_lap.png", dpi=130)
        plt.close(fig)


def compare_plots(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    ax = axes[0]
    for arms, (df, laps) in results.items():
        if len(laps):
            ax.plot(laps.wind_speed, laps.drag_mean, color=POSE_COLORS[arms], label=arms)
            ax.annotate(arms, (laps.wind_speed.iloc[-1], laps.drag_mean.iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", color=INK2, fontsize=9)
    ax.set_xlabel("Wind speed (m/s)")
    ax.set_title("Mean drag along the wind per lap (N), by arm pose", loc="left")
    ax.legend(loc="upper left")
    ax = axes[1]
    names = list(results)
    vals = [results[a][1].attrs["fall"]["wind_speed"] if results[a][1].attrs.get("fall") else np.nan for a in names]
    ax.barh(names, vals, color=[POSE_COLORS[a] for a in names], height=0.55)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.1f} m/s" if np.isfinite(v) else "did not fall", (np.nan_to_num(v), i), xytext=(4, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_xlabel("Wind speed (m/s)")
    ax.set_title("Wind speed at which it fell, by arm pose", loc="left")
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    fig.savefig(out / "compare_arm_poses.png", dpi=130)
    plt.close(fig)


args_wind_dir = [90.0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", default="down", choices=list(ARM_POSES) + ["all"])
    p.add_argument("--speed", type=float, default=0.5, help="commanded forward speed (m/s)")
    p.add_argument("--turn", type=float, default=0.5, help="commanded yaw rate (rad/s)")
    p.add_argument("--wind-dir", type=float, default=90.0, help="direction wind blows toward (deg from +x)")
    p.add_argument("--start", type=float, default=0.0, help="wind speed of the first lap (m/s)")
    p.add_argument("--step", type=float, default=0.5, help="wind increase between laps (m/s)")
    p.add_argument("--max-wind", type=float, default=40.0)
    p.add_argument("--ramp", type=float, default=1.0, help="seconds to change wind between laps")
    p.add_argument("--settle", type=float, default=2.0, help="seconds of walking before the first lap")
    p.add_argument("--lap-timeout", type=float, default=3.0, help="abort a lap after this many x the expected time")
    p.add_argument("--view", action="store_true", help="show live in the MuJoCo viewer (real time)")
    p.add_argument("--out", default="runs/wind_circle")
    args = p.parse_args()
    args_wind_dir[0] = args.wind_dir

    poses = list(ARM_POSES) if args.arms == "all" else [args.arms]
    root = Path(args.out)
    results = {}
    for arms in poses:
        out = root / arms
        out.mkdir(parents=True, exist_ok=True)
        print(f"Arms {arms}: {args.speed} m/s, {args.turn} rad/s (radius {abs(args.speed / args.turn):.2f} m), "
              f"wind toward {args.wind_dir:.0f} deg, +{args.step} m/s per lap")
        t0 = time.time()
        df, laps, gait = run(arms, args, viewer_mode=args.view)
        df.to_csv(out / "samples.csv", index=False)
        laps.to_csv(out / "laps.csv", index=False)
        gait.to_csv(out / "gait_500hz.csv.gz", index=False)
        make_plots(df, laps, arms, out)
        results[arms] = (df, laps)
        print(f"  [{arms}] {len(laps)} laps, {len(df)} samples, {time.time() - t0:.0f} s wall -> {out}")
    if len(results) > 1:
        compare_plots(results, root)
        print(f"Comparison plot -> {root / 'compare_arm_poses.png'}")
    import gait_analysis
    gait_analysis.main([str(root), "--wind-dir", str(args.wind_dir)] + poses)


if __name__ == "__main__":
    main()

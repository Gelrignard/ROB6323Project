"""Gait analysis of the circle-in-the-wind experiment (reads runs/wind_circle/<pose>/gait_500hz.csv.gz).

Footfalls are detected from each foot's ground contact force (500 Hz). For every stride
(one foot's touchdown to its next touchdown) it computes timing, step geometry, foot
clearance, where the foot lands relative to the body's center of mass, peak contact force
and peak leg joint torques, tagged with the wind speed and the wind's direction relative
to the robot at touchdown.

    python gait_analysis.py runs/wind_circle bent down out up

Outputs:
    <pose>/strides.csv              one row per stride
    <pose>/gait_by_wind_angle.png   gait measures vs wind direction, one line per lap
    gait_vs_wind_speed.png          gait measures vs wind speed, one line per arm pose
    gait_summary.csv                calm lap vs strongest full lap, per pose
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DT = 0.002            # physics step (s)
CLOCK = 0.8           # Unitree policy's gait clock period (s)
CONTACT_N = 15.0      # contact threshold on normal force (N); robot weighs ~340 N
MIN_RUN = 10          # samples (20 ms): shorter contacts/gaps are treated as noise
TORQUE_JOINTS = ["hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll"]


def runs_of(mask):
    """Start/end indices (end exclusive) of True runs, after closing short gaps and
    dropping short blips."""
    m = mask.astype(np.int8)
    # close gaps shorter than MIN_RUN
    idx = np.flatnonzero(np.diff(np.r_[0, m, 0]))
    starts, ends = idx[::2], idx[1::2]
    keep_s, keep_e = [], []
    for s, e in zip(starts, ends):
        if keep_e and s - keep_e[-1] < MIN_RUN:
            keep_e[-1] = e
        else:
            keep_s.append(s)
            keep_e.append(e)
    out = [(s, e) for s, e in zip(keep_s, keep_e) if e - s >= MIN_RUN]
    return out


def heading_frame(vx, vy, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return c * vx + s * vy, -s * vx + c * vy


def strides_for(g, wind_dir, completed_laps):
    rows = []
    wd = np.asarray(wind_dir)[:2]
    for side, other, sign in (("l", "r", 1.0), ("r", "l", -1.0)):
        force = g[f"{side}force"].to_numpy()
        contacts = runs_of(force > CONTACT_N)
        z = g[f"{side}foot_z"].to_numpy()
        fx, fy = g[f"{side}foot_x"].to_numpy(), g[f"{side}foot_y"].to_numpy()
        ox, oy = g[f"{other}foot_x"].to_numpy(), g[f"{other}foot_y"].to_numpy()
        cx, cy = g.com_x.to_numpy(), g.com_y.to_numpy()
        yaw, lap, ws, cnt = g.yaw.to_numpy(), g.lap.to_numpy(), g.wind_speed.to_numpy(), g.counter.to_numpy()
        ofz = g[f"{other}force"].to_numpy()
        for (s0, e0), (s1, _) in zip(contacts[:-1], contacts[1:]):
            if lap[s0] < 0 or lap[s0] != lap[s1]:
                continue  # skip strides that cross a lap boundary or happen during ramps
            stance, swing = (e0 - s0) * DT, (s1 - e0) * DT
            # landing (touchdown s1) relative to the COM, in the heading frame
            rel_x, rel_y = fx[s1] - cx[s1], fy[s1] - cy[s1]
            fwd, left = heading_frame(rel_x, rel_y, yaw[s1])
            st_fwd, st_left = heading_frame(fx[s1] - ox[s1], fy[s1] - oy[s1], yaw[s1])
            w_from = -wd
            wf_fwd, wf_left = heading_frame(w_from[0], w_from[1], yaw[s1])
            row = dict(
                foot=side, lap=int(lap[s1]), lap_completed=int(lap[s1]) in completed_laps,
                t=s1 * DT, wind_speed=ws[s1], wind_from_deg=np.degrees(np.arctan2(wf_left, wf_fwd)),
                stride_time=(s1 - s0) * DT, stance_time=stance, swing_time=swing,
                duty_factor=stance / ((s1 - s0) * DT),
                double_support=float(np.mean(ofz[s0:e0] > CONTACT_N)),
                stride_length=float(np.hypot(fx[s1] - fx[s0], fy[s1] - fy[s0])),
                step_length=st_fwd, step_width=abs(st_left),
                clearance_cm=100 * float(z[e0:s1].max() - z[s1]) if s1 > e0 else 0.0,
                place_fwd=fwd, place_out=sign * left,                     # outward = away from body midline
                place_downwind=rel_x * wd[0] + rel_y * wd[1],             # + = foot lands downwind of COM
                clock_phase_td=(cnt[s1] * DT % CLOCK) / CLOCK,
                peak_force=float(force[s0:e0].max()),
            )
            for j in TORQUE_JOINTS:
                tau = g[f"tau_{'left' if side == 'l' else 'right'}_{j}"].to_numpy()[s0:e0]
                row[f"peak_tau_{j}"] = float(np.abs(tau).max())
            rows.append(row)
    return pd.DataFrame(rows).sort_values("t").reset_index(drop=True)


PANELS_SPEED = [
    ("stride_time", "Stride time (s)"),
    ("duty_factor", "Duty factor (stance / stride)"),
    ("stride_length", "Stride length (m)"),
    ("step_width", "Step width (m)"),
    ("clearance_cm", "Foot clearance in swing (cm)"),
    ("place_downwind", "Foot landing downwind of COM (m)"),
    ("peak_tau_hip_roll", "Peak hip-roll torque in stance (N·m)"),
    ("peak_tau_ankle_roll", "Peak ankle-roll torque in stance (N·m)"),
]
PANELS_ANGLE = [
    ("stride_length", "Stride length (m)"),
    ("step_width", "Step width (m)"),
    ("clearance_cm", "Foot clearance (cm)"),
    ("place_downwind", "Foot landing downwind of COM (m)"),
    ("peak_tau_hip_roll", "Peak hip-roll torque (N·m)"),
    ("duty_factor", "Duty factor"),
]


def plot_vs_speed(all_strides, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from wind_circle_experiment import INK2, POSE_COLORS, _style
    _style(plt)
    fig, axes = plt.subplots(4, 2, figsize=(11, 13), constrained_layout=True)
    for ax, (col, title) in zip(axes.flat, PANELS_SPEED):
        for pose, s in all_strides.items():
            s = s[s.lap_completed]
            grp = s.groupby("wind_speed")[col]
            med, q1, q3 = grp.median(), grp.quantile(0.25), grp.quantile(0.75)
            color = POSE_COLORS[pose]
            ax.fill_between(med.index, q1, q3, color=color, alpha=0.12, lw=0)
            ax.plot(med.index, med.values, color=color, label=pose, lw=1.8)
            ax.annotate(pose, (med.index[-1], med.values[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", color=INK2, fontsize=8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Wind speed for the lap (m/s)")
    axes.flat[0].legend(loc="upper left")
    fig.suptitle("How wind changes the G1's gait (Unitree walking policy, 1 m circle)\n"
                 "line = median per lap, band = middle 50% of strides; full laps only",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(out / "gait_vs_wind_speed.png", dpi=120)
    plt.close(fig)


def plot_vs_angle(s, pose, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from wind_circle_experiment import BLUE_RAMP, _style
    _style(plt)
    s = s[s.lap_completed]
    bins = np.arange(-180, 181, 30)
    centers = (bins[:-1] + bins[1:]) / 2
    # Pool laps into wind-speed bands (ordinal blue ramp, light = calm -> dark = strong).
    edges = [0, 2.5, 5, 7.5, np.inf]
    labels = ["0-2 m/s", "2.5-4.5 m/s", "5-7 m/s", "7.5+ m/s"]
    colors = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
    band = pd.cut(s.wind_speed, edges, right=False, labels=labels)
    fig, axes = plt.subplots(3, 2, figsize=(11, 11), sharex=True, constrained_layout=True)
    for ax, (col, title) in zip(axes.flat, PANELS_ANGLE):
        for lab, color in zip(labels, colors):
            B = s[band == lab]
            if len(B) < 20:
                continue
            idx = np.digitize(B.wind_from_deg, bins) - 1
            grp = pd.Series(B[col].values).groupby(idx)
            med = grp.median().reindex(range(len(centers)))
            q1, q3 = grp.quantile(0.25).reindex(range(len(centers))), grp.quantile(0.75).reindex(range(len(centers)))
            ax.fill_between(centers, q1, q3, color=color, alpha=0.12, lw=0)
            ax.plot(centers, med.values, color=color, lw=1.8, marker="o", ms=4, label=lab)
        ax.set_title(title, loc="left")
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_xticklabels(["-180\ntail", "-90\nfrom right", "0\nhead", "90\nfrom left", "180\ntail"])
    for ax in axes[-1]:
        ax.set_xlabel("Wind comes from (deg, relative to heading at touchdown)")
    axes.flat[0].legend(loc="upper center", title="wind speed", ncol=2)
    fig.suptitle(f"Gait vs wind direction - arms {pose}\nmedian per 30 deg of heading, band = middle 50% of strides; "
                 "laps pooled by wind speed, full laps only",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(out / "gait_by_wind_angle.png", dpi=120)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("poses", nargs="+")
    p.add_argument("--wind-dir", type=float, default=90.0)
    a = p.parse_args(argv)
    root = Path(a.root)
    wind_dir = np.array([np.cos(np.radians(a.wind_dir)), np.sin(np.radians(a.wind_dir)), 0.0])
    all_strides, summary = {}, []
    for pose in a.poses:
        d = root / pose
        g = pd.read_csv(d / "gait_500hz.csv.gz")
        laps = pd.read_csv(d / "laps.csv")
        completed = set(laps.lap[laps.completed])
        s = strides_for(g, wind_dir, completed)
        s.to_csv(d / "strides.csv", index=False)
        plot_vs_angle(s, pose, d)
        all_strides[pose] = s
        full = s[s.lap_completed]
        for name, L in (("calm", full[full.wind_speed == 0]), ("strongest full lap", full[full.wind_speed == full.wind_speed.max()])):
            row = dict(pose=pose, lap=name, wind_speed=L.wind_speed.iloc[0], strides=len(L))
            row.update({c: L[c].median() for c, _ in PANELS_SPEED})
            row["place_downwind_spread"] = L.place_downwind.quantile(0.9) - L.place_downwind.quantile(0.1)
            summary.append(row)
        print(f"  [{pose}] {len(s)} strides ({len(full)} in full laps) -> {d / 'strides.csv'}")
    plot_vs_speed(all_strides, root)
    sm = pd.DataFrame(summary)
    sm.to_csv(root / "gait_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 3):
        print(sm.drop(columns=["place_downwind_spread"]).to_string(index=False))
    print(f"Gait plots -> {root / 'gait_vs_wind_speed.png'} and <pose>/gait_by_wind_angle.png")


if __name__ == "__main__":
    main()

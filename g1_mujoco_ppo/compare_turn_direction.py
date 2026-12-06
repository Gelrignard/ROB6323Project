"""Compare the circle-in-the-wind experiment walked counter-clockwise (runs/wind_circle)
and clockwise (runs/wind_circle_cw).

    python compare_turn_direction.py

Outputs runs/turn_direction/: compare_falls.png, compare_by_angle.png, comparison.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from wind_circle_experiment import INK, INK2, _style

RUNS = {"counter-clockwise": Path("runs/wind_circle"), "clockwise": Path("runs/wind_circle_cw")}
COLORS = {"counter-clockwise": "#2a78d6", "clockwise": "#eb6834"}   # categorical slots 1-2
POSES = ["bent", "down", "out", "up"]
OUT = Path("runs/turn_direction")
SECTORS = [(-45, 45, "head"), (45, 135, "from left"), (-135, -45, "from right")]


def sector(a):
    for lo, hi, name in SECTORS:
        if lo <= a < hi:
            return name
    return "tail"


def load(run, pose):
    d = run / pose
    return pd.read_csv(d / "laps.csv"), pd.read_csv(d / "samples.csv"), pd.read_csv(d / "strides.csv")


def summary_rows():
    rows = []
    for name, run in RUNS.items():
        for pose in POSES:
            laps, smp, st = load(run, pose)
            full = laps[laps.completed]
            fl = smp[smp.lap == smp.lap.max()]
            onset = fl[fl.lean_deg > 20]
            hi = smp[smp.lap.isin(full.lap) & (smp.wind_speed >= 7.5)].copy()
            hi["sector"] = hi.wind_from_deg.apply(sector)
            sh = st[st.lap_completed & (st.wind_speed >= 7.5)].copy()
            sh["sector"] = sh.wind_from_deg.apply(sector)
            row = dict(direction=name, pose=pose, last_full=full.wind_speed.max(),
                       fell_at=smp.wind_speed.iloc[-1],
                       fall_onset_from_deg=onset.wind_from_deg.iloc[0] if len(onset) else np.nan,
                       incomplete_laps=",".join(f"{v:.1f}" for v in laps.wind_speed[~laps.completed]),
                       drift_last=full.center_drift_per_lap.iloc[-1], lap_time_last=full.lap_time.iloc[-1],
                       radius_calm=full.circle_radius.iloc[0])
            for sec in ("head", "from left", "from right", "tail"):
                a, b = hi[hi.sector == sec], sh[sh.sector == sec]
                row[f"v_fwd[{sec}]"] = a.v_fwd.mean()
                row[f"v_left[{sec}]"] = a.v_left.mean()
                row[f"stride[{sec}]"] = b.stride_length.median()
                row[f"hip_tau[{sec}]"] = b.peak_tau_hip_roll.median()
            rows.append(row)
    return pd.DataFrame(rows)


def plot_falls(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
    y = np.arange(len(POSES))
    h = 0.36
    ax = axes[0]
    for i, name in enumerate(RUNS):
        s = df[df.direction == name].set_index("pose").loc[POSES]
        ax.barh(y + (i - 0.5) * h, s.fell_at, height=h - 0.04, color=COLORS[name], label=name)
        for yy, v in zip(y + (i - 0.5) * h, s.fell_at):
            ax.annotate(f"{v:.1f}", (v, yy), xytext=(4, 0), textcoords="offset points", va="center",
                        color=INK, fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(POSES)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Wind speed of the lap in which it fell (m/s)")
    ax.set_title("Wind speed at which it fell", loc="left")
    ax.set_xlim(0, 15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    ax = axes[1]
    for i, name in enumerate(RUNS):
        s = df[df.direction == name].set_index("pose").loc[POSES]
        ax.plot(s.fall_onset_from_deg, y + (i - 0.5) * h, ls="none", marker="o", ms=9, color=COLORS[name],
                mec="#fcfcfb", mew=2, label=name)
    ax.set_yticks(y)
    ax.set_yticklabels(POSES)
    ax.invert_yaxis()
    ax.set_xlim(-185, 185)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xticklabels(["-180 tail", "-90 from right", "0 head", "90 from left", "180 tail"])
    ax.set_title("Where the wind came from when the fall started", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.savefig(OUT / "compare_falls.png", dpi=130)
    plt.close(fig)


def plot_by_angle(pose="down"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    bins = np.arange(-180, 181, 30)
    centers = (bins[:-1] + bins[1:]) / 2
    panels = [("smp", "v_fwd", "Forward walking speed (m/s)"),
              ("smp", "v_left", "Sideways drift speed, + = left (m/s)"),
              ("st", "stride_length", "Stride length (m)"),
              ("st", "peak_tau_hip_roll", "Peak hip-roll torque in stance (N·m)")]
    # Same wind-speed range for both directions: 7.5 m/s up to the lower of the two last full laps.
    top = min(load(run, pose)[0].query("completed").wind_speed.max() for run in RUNS.values())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, constrained_layout=True)
    for ax, (src, col, title) in zip(axes.flat, panels):
        for name, run in RUNS.items():
            laps, smp, st = load(run, pose)
            full = set(laps.lap[laps.completed])
            data = smp[smp.lap.isin(full)] if src == "smp" else st[st.lap_completed]
            data = data[(data.wind_speed >= 7.5) & (data.wind_speed <= top)]
            idx = np.digitize(data.wind_from_deg, bins) - 1
            grp = pd.Series(data[col].values).groupby(idx)
            agg = (grp.mean() if src == "smp" else grp.median()).reindex(range(len(centers)))
            ax.plot(centers, agg.values, color=COLORS[name], marker="o", ms=4, label=name)
        ax.set_title(title, loc="left")
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_xticklabels(["-180\ntail", "-90\nfrom right", "0\nhead", "90\nfrom left", "180\ntail"])
    for ax in axes[1]:
        ax.set_xlabel("Wind comes from (deg, relative to robot heading)")
    axes.flat[0].legend(loc="upper center")
    fig.suptitle(f"Turn direction vs wind direction - arms {pose}, full laps at 7.5-{top:.1f} m/s (both directions)\n"
                 "speeds: mean per 30 deg; stride and torque: median per 30 deg",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.savefig(OUT / "compare_by_angle.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = summary_rows()
    df.to_csv(OUT / "comparison.csv", index=False)
    plot_falls(df)
    plot_by_angle("down")
    cols = ["direction", "pose", "last_full", "fell_at", "fall_onset_from_deg", "incomplete_laps", "drift_last",
            "lap_time_last"]
    with pd.option_context("display.width", 220, "display.precision", 2):
        print(df[cols].to_string(index=False))
        print()
        sec_cols = [c for c in df.columns if c.startswith(("v_fwd", "v_left", "stride", "hip_tau"))]
        print(df[["direction", "pose"] + sec_cols].round(2).to_string(index=False))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

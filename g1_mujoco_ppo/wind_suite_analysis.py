"""Analyse a wind_suite.py output folder: tables and plots with error bars across seeds.

    python wind_suite_analysis.py                                   # runs/suite_v3 vs runs/suite_v2
    python wind_suite_analysis.py --suite runs/suite_v2 --compare "" # raw-drag suite on its own

Outputs in the suite folder (plots/ and tables/):
  falls_table.csv           fall speed by case (mean, SD, min, max, fall-onset wind angle)
  baseline.csv              no-training baseline per case: fall speed stats + lean, margins, speed,
                            heading error, drift and drag at 4 / 8 / 12 m/s (for comparing a trained policy)
  drag_correction.csv/.png  fall speed per case, corrected drag vs raw drag (--compare)
  circles_arms.png          circle fall speeds by arm pose
  levels.csv                per run and wind level: drag, lean, margins, drift, heading error
  statue.png                1  tip-over validation
  fall_by_angle.png         1/3/7/8  fall speed vs wind angle, walking and stepping in place, all conditions
  turn_in_place.png         2  drift per turn and lean vs wind angle while turning in place
  circles_seeds.png         4  circle fall speeds, both turn directions
  lean.png                  5  fall speed vs waist pitch, facing into / away / sideways
  gusts.png, gusts.csv      7  survival vs wind speed (steady vs Dryden), recovery time after gusts
  log_profile.png           8  drag with the log profile vs uniform wind at the same 1 m speed
  gait_walk.png             gait vs wind speed by angle (walking, uniform)
  margins_vs_wind.png       CoP and XCoM margins vs wind speed
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from wind_circle_experiment import INK, INK2, SURFACE, _style

COND_COLORS = {"uniform": "#2a78d6", "log": "#eb6834", "dryden": "#1baf7a", "log_dryden": "#eda100",
               "log_gust": "#1baf7a"}                                       # categorical slots 1-4
COND_LABELS = {"uniform": "uniform, steady", "log": "log profile, steady", "dryden": "uniform + Dryden gusts",
               "log_dryden": "log profile + Dryden gusts", "log_gust": "log profile + OU gusts"}
ANGLE_COLORS = {0: "#2a78d6", 90: "#eb6834", 180: "#1baf7a", -90: "#eda100"}
ANGLE_LABELS = {0: "headwind (0°)", 90: "from left (+90°)", 180: "tailwind (180°)", -90: "from right (-90°)"}
XT = {-180: "-180\ntail", -90: "-90\nfrom right", 0: "0\nhead", 90: "90\nfrom left", 180: "180\ntail"}


def angle_axis(ax, angles):
    ax.set_xticks(angles)
    ax.set_xticklabels([XT.get(a, str(a)) for a in angles])


def load(suite):
    s = pd.read_csv(suite / "summary.csv")
    if "error" in s:
        bad = s[s.error.notna()]
        if len(bad):
            print(f"{len(bad)} runs failed:", bad.id.tolist())
        s = s[s.error.isna()].copy()
    for col, default in (("waist_deg", 0), ("turn", np.nan), ("angle", np.nan), ("arms", "down"), ("drag", "raw"),
                         ("model", "29dof"), ("torque", "g1_29dof")):
        if col not in s:
            s[col] = default
    s["waist_deg"] = s["waist_deg"].fillna(0)
    s["arms"] = s["arms"].fillna("down")
    s["model"] = s["model"].fillna("29dof")
    s["case_set"] = np.where(s.model == "12dof", "12dof", s.arms)    # model / arm-pose variant
    s["fall_speed_eff"] = np.where(s.fell, s.fall_level_speed, s.max_wind)
    return s


def level_stats(suite, s):
    rows = []
    for _, r in s.iterrows():
        f = suite / "logs" / f"{r['id']}.csv.gz"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        h = df[df.level > 0]
        for lvl, L in h.groupby("level"):
            row = dict(id=r["id"], kind=r["kind"], condition=r["condition"], angle=r["angle"], turn=r["turn"],
                       waist_deg=r["waist_deg"], arms=r["arms"], model=r["model"], seed=r["seed"],
                       wind=lvl * r["step"],
                       drag=L.drag_along.mean(), lean=L.lean_deg.mean(), cop_mean=L.cop_margin.mean(),
                       xcom_mean=L.xcom_margin.mean(), xcom_p05=L.xcom_margin.quantile(0.05),
                       heading_err=L.heading_err_deg.abs().mean() if "heading_err_deg" in L else np.nan,
                       v_fwd=L.v_fwd.mean(), v_left=L.v_left.mean(), duration=L.t.iloc[-1] - L.t.iloc[0])
            if "drift_in_level" in L:
                row.update(level_drift=float(np.hypot(L.x.iloc[-1] - L.x.iloc[0], L.y.iloc[-1] - L.y.iloc[0])),
                           level_drift_downwind=float(L.drift_downwind.iloc[-1] - L.drift_downwind.iloc[0]),
                           cross_err_max=L.path_cross_err.abs().max(), along_err_end=L.path_along_err.iloc[-1])
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- plots
def p_statue(suite, plt, out):
    f = suite / "statue.csv"
    if not f.exists():
        return
    sv = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    labels = {0: "headwind", 90: "from left", 180: "tailwind", -90: "from right"}
    y = np.arange(len(sv))
    ax.barh(y, sv.v_tip_textbook_hi - sv.v_tip_textbook_lo, left=sv.v_tip_textbook_lo, color="#b7d3f6",
            height=0.5, label="textbook (silhouette area, Cd 1.0-1.3)")
    ax.plot(sv.v_tip_model_moment, y, "D", color="#eb6834", ms=8, mec=SURFACE, mew=1.5,
            label="hand calc. with the model's drag moment")
    ax.plot(sv.v_tip_sim, y, "o", color=INK, ms=7, mec=SURFACE, mew=1.5, label="simulation")
    ax.set_yticks(y)
    ax.set_yticklabels([labels[int(a)] for a in sv.wind_from_deg])
    ax.invert_yaxis()
    ax.set_xlabel("Wind speed at which the rigid robot starts to tip (m/s)")
    ax.set_title("1. Tip-over validation (rigid robot, arms down): F h = m g d", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "statue.png", dpi=130)
    plt.close(fig)


def p_fall_by_angle(s, plt, out):
    panels = [("walk", [-180, -135, -90, -45, 0, 45, 90, 135, 180], "3. Walking straight (0.5 m/s)"),
              ("stand", [-180, -90, 0, 90, 180], "1. Stepping in place (zero speed command)")]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.6, 1]))
    for ax, (kind, angles, title) in zip(axes, panels):
        k = s[(s.kind == kind) & (s.waist_deg == 0)]
        conds = [c for c in COND_COLORS if c in set(k.condition)]
        for j, cond in enumerate(conds):
            g = k[k.condition == cond].groupby("angle").fall_speed_eff.agg(["mean", "std"])
            if 180 in g.index:
                g.loc[-180] = g.loc[180]
            g = g.reindex(angles)
            off = (j - (len(conds) - 1) / 2) * 3.5
            ax.errorbar(np.array(angles) + off, g["mean"], yerr=g["std"], color=COND_COLORS[cond], marker="o",
                        ms=6, capsize=3, lw=1.8, label=COND_LABELS[cond], mec=SURFACE, mew=1.5)
        angle_axis(ax, angles)
        ax.set_xlabel("Wind comes from (deg, relative to the heading the robot holds)")
        ax.set_title(f"{title}: fell at (m/s)", loc="left")
        ax.legend(loc="lower center", fontsize=8.5)
    fig.suptitle("Fall wind speed vs wind direction - mean ± 1 SD over seeds, arms down; log profile speeds at 1 m",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.savefig(out / "fall_by_angle.png", dpi=130)
    plt.close(fig)


def p_turn(suite, s, lv, plt, out):
    t = s[s.kind == "turn"]
    if t.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    ax = axes[0]
    L = lv[lv.kind == "turn"]
    for turn, label, color in ((0.5, "turning left (ccw)", "#2a78d6"), (-0.5, "turning right (cw)", "#eb6834")):
        g = L[L.turn == turn].groupby("wind").level_drift.agg(["mean", "std", "count"])
        g = g[g["count"] >= 3]
        ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=color, alpha=0.15, lw=0)
        ax.plot(g.index, g["mean"], color=color, label=label)
    ax.set_xlabel("Wind speed (m/s)")
    ax.set_title("Drift per full turn (m)", loc="left")
    ax.legend(loc="upper left")
    # lean and XCoM margin vs wind angle at high wind (all turn runs, levels >= 60% of each run's fall speed)
    bins = np.arange(-180, 181, 30)
    cen = (bins[:-1] + bins[1:]) / 2
    for ax, col, title in ((axes[1], "lean_deg", "Lean (deg) vs wind angle, strong wind"),
                           (axes[2], "xcom_margin", "XCoM margin (m) vs wind angle, strong wind")):
        for turn, color in ((0.5, "#2a78d6"), (-0.5, "#eb6834")):
            vals = []
            for _, r in t[t.turn == turn].iterrows():
                df = pd.read_csv(suite / "logs" / f"{r['id']}.csv.gz")
                cut = 0.6 * (r.fall_speed_eff or 1)
                vals.append(df[(df.level > 0) & (df.wind_mean >= cut)][["wind_from_deg", col]])
            v = pd.concat(vals)
            g = v.groupby(np.digitize(v.wind_from_deg, bins) - 1)[col].mean().reindex(range(len(cen)))
            ax.plot(cen, g.values, color=color, marker="o", ms=4)
        angle_axis(ax, [-180, -90, 0, 90, 180])
        ax.set_xlabel("Wind comes from (deg, relative to heading)")
        ax.set_title(title, loc="left")
    fig.suptitle("2. Turning in place (0 m/s, ±0.5 rad/s), uniform wind, 5 seeds; one full turn per wind level",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.savefig(out / "turn_in_place.png", dpi=130)
    plt.close(fig)


def p_circles(s, plt, out):
    c = s[s.kind == "circle"]
    if c.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 3.6), constrained_layout=True)
    for i, (turn, label, color) in enumerate(((0.5, "counter-clockwise", "#2a78d6"), (-0.5, "clockwise", "#eb6834"))):
        v = c[c.turn == turn].fall_speed_eff.values
        ax.scatter(v, np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), color=color, s=40,
                   edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.errorbar(v.mean(), i, xerr=v.std(ddof=1) if len(v) > 1 else 0, color=INK, capsize=5, marker="|", ms=18)
        ax.annotate(f"mean {v.mean():.1f} ± {v.std(ddof=1):.1f} m/s", (v.max(), i), xytext=(10, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["counter-clockwise", "clockwise"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(c.fall_speed_eff.min() - 1, c.fall_speed_eff.max() + 3.5)
    ax.set_xlabel("Wind speed of the lap in which it fell (m/s)")
    ax.set_title("4. Circles (1 m), arms down, uniform wind: seeds per turn direction", loc="left")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "circles_seeds.png", dpi=130)
    plt.close(fig)


def p_lean(s, plt, out):
    k = s[(s.condition == "uniform") & s.kind.isin(["stand", "walk"]) & s.angle.isin([0, 180, 90])]
    if k.waist_deg.nunique() < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True, sharey=True)
    face = {0: ("facing into the wind", "#2a78d6"), 180: ("back to the wind", "#1baf7a"),
            90: ("wind from the left", "#eb6834")}
    for ax, kind in zip(axes, ("stand", "walk")):
        for ang, (label, color) in face.items():
            g = k[(k.kind == kind) & (k.angle == ang)].groupby("waist_deg").fall_speed_eff.agg(["mean", "std"])
            ax.errorbar(g.index + {0: -0.6, 180: 0, 90: 0.6}[ang], g["mean"], yerr=g["std"], color=color, marker="o",
                        ms=6, capsize=3, label=label, mec=SURFACE, mew=1.5)
        ax.set_xticks([-10, 0, 10, 20])
        ax.set_xticklabels(["-10°\n(back)", "0°", "+10°", "+20°\n(forward)"])
        ax.set_xlabel("Waist pitch, locked (deg)")
        ax.set_title(f"{'Stepping in place' if kind == 'stand' else 'Walking 0.5 m/s'}: fell at (m/s)", loc="left")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.0, -0.2), ncol=3)
    fig.suptitle("5. Leaning: does a locked forward or backward torso lean change wind tolerance? "
                 "(uniform wind, mean ± SD over seeds)", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.savefig(out / "lean.png", dpi=130)
    plt.close(fig)


def gust_recovery(suite, s, sigma_ratio=0.196):
    """Gust events in Dryden runs: along-wind peaks more than 1 sigma above the mean wind, at
    least 2 s apart. For each: the lean it caused (peak lean within 2 s minus the level median)
    and the recovery time (from the gust peak until the lean falls back below the level median
    + 25% of that disturbance; censored at 6 s). Gusts followed by a fall within 6 s count as falls."""
    rows = []
    for _, r in s[s.condition.str.contains("dryden")].iterrows():
        df = pd.read_csv(suite / "logs" / f"{r['id']}.csv.gz")
        t, lean, wref, wmean, lvl = (df[c].values for c in ("t", "lean_deg", "wind_ref", "wind_mean", "level"))
        last_t = t[-1]
        for L in np.unique(lvl[lvl > 0]):
            idx = np.flatnonzero(lvl == L)
            base = np.median(lean[idx])
            thr = wmean[idx[0]] * (1 + sigma_ratio)
            i = idx[0]
            while i <= idx[-1]:
                if wref[i] > thr:
                    j = i
                    while j + 1 <= idx[-1] and wref[j + 1] > thr:
                        j += 1
                    pk = i + int(np.argmax(wref[i:j + 1]))
                    win = (t >= t[pk]) & (t <= t[pk] + 2)
                    dist = lean[win].max() - base
                    fell = bool(r.fell) and last_t - t[pk] <= 6
                    rec = np.nan
                    if not fell and dist > 0.5:
                        after = np.flatnonzero((t > t[pk] + 0.02) & (t <= t[pk] + 6))
                        peak_i = after[np.argmax(lean[after])] if len(after) else pk
                        back = np.flatnonzero((t > t[peak_i]) & (t <= t[pk] + 6) & (lean <= base + 0.25 * dist))
                        rec = t[back[0]] - t[pk] if len(back) else np.inf
                    rows.append(dict(id=r["id"], kind=r["kind"], condition=r["condition"], angle=r["angle"],
                                     wind=L * r["step"], gust_peak=wref[pk], gust_ratio=wref[pk] / wmean[pk],
                                     lean_disturbance=dist, recovery_s=rec, fell_after=fell))
                    i = int(np.searchsorted(t, t[pk] + 2.0))
                else:
                    i += 1
    return pd.DataFrame(rows)


def p_gusts(suite, s, plt, out):
    if not s.condition.str.contains("dryden").any():
        return None
    g = gust_recovery(suite, s)
    g.to_csv(out.parent / "tables" / "gusts.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    for ax, kind in zip(axes[:2], ("walk", "stand")):
        for cond in ("uniform", "dryden", "log", "log_dryden"):
            k = s[(s.kind == kind) & (s.condition == cond) & (s.waist_deg == 0)]
            if k.empty:
                continue
            ws = np.arange(0, 20.5, 0.5)
            surv = [(k.fall_speed_eff > w).mean() for w in ws]
            ax.step(ws, surv, where="post", color=COND_COLORS[cond], label=COND_LABELS[cond],
                    ls="-" if "dryden" in cond else "--")
        ax.set_xlabel("Mean wind speed (m/s)")
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"{'Walking' if kind == 'walk' else 'Stepping in place'}: share of runs still up (all angles)", loc="left")
        ax.legend(loc="lower left", fontsize=8.5)
    ax = axes[2]
    if len(g):
        rec = g[np.isfinite(g.recovery_s)]
        b = rec.groupby((rec.wind // 2) * 2).recovery_s.agg(["median", lambda x: x.quantile(0.25),
                                                            lambda x: x.quantile(0.75), "count"])
        b.columns = ["median", "q1", "q3", "n"]
        b = b[b.n >= 10]
        ax.fill_between(b.index + 1, b.q1, b.q3, color="#b7d3f6", lw=0)
        ax.plot(b.index + 1, b["median"], color="#2a78d6", marker="o", ms=5)
        fr = g.groupby((g.wind // 2) * 2).fell_after.agg(["mean", "count"])
        lines = ["gusts followed by a fall:"] + [f"{int(x)}-{int(x) + 2} m/s: {100 * v:.0f}% of {int(n)}"
                                                for x, (v, n) in fr.iterrows() if n >= 5]
        ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=7.5, color=INK2)
    ax.set_xlabel("Mean wind speed (m/s)")
    ax.set_title("Recovery time after a gust (s)\nmedian, band = middle 50%; Dryden runs", loc="left")
    fig.suptitle("7. Gusts: steady wind vs Dryden turbulence (σ = 0.196 × mean wind, L_u = 23 m)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.savefig(out / "gusts.png", dpi=130)
    plt.close(fig)
    return g


def p_log(lv, plt, out):
    u = lv[(lv.condition == "uniform") & (lv.waist_deg == 0) & lv.kind.isin(["walk", "stand"])]
    l = lv[(lv.condition == "log") & (lv.waist_deg == 0) & lv.kind.isin(["walk", "stand"])]
    if l.empty:
        return None
    gu = u.groupby(["kind", "angle", "wind"]).drag.mean()
    gl = l.groupby(["kind", "angle", "wind"]).drag.mean()
    ratio = (gu / gl).dropna()
    ratio = ratio[ratio.index.get_level_values("wind") >= 2]
    fig, ax = plt.subplots(figsize=(9, 4.4), constrained_layout=True)
    for kind, color in (("walk", "#2a78d6"), ("stand", "#eb6834")):
        r = ratio.xs(kind, level="kind").groupby("wind").agg(["mean", "std"])
        ax.fill_between(r.index, r["mean"] - r["std"], r["mean"] + r["std"], color=color, alpha=0.15, lw=0)
        ax.plot(r.index, r["mean"], color=color, label=kind + "ing" if kind == "walk" else "stepping in place")
    ax.axhline(1, color=INK2, lw=1)
    ax.set_xlabel("Wind speed at 1 m height (m/s)")
    ax.set_title("8. How much a uniform wind overstates the push: drag ratio uniform / log profile\n"
                 "(same speed at 1 m; mean over angles and seeds, band = ±1 SD)", loc="left")
    ax.legend(loc="upper right")
    fig.savefig(out / "log_profile.png", dpi=130)
    plt.close(fig)
    return float(ratio.mean())


def p_gait(suite, s, plt, out):
    k = s[(s.kind == "walk") & (s.condition == "uniform") & (s.waist_deg == 0) & s.angle.isin([0, 90, 180, -90])]
    if k.empty or not (suite / "strides").exists():
        return
    parts = []
    for _, r in k.iterrows():
        f = suite / "strides" / f"{r['id']}.csv"
        if f.exists() and f.stat().st_size > 5:
            d = pd.read_csv(f)
            d["angle"] = r.angle
            parts.append(d[d.level > 0])
    st = pd.concat(parts)
    st["wind"] = st.wind_mean.round(1)
    panels = [("stride_length", "Stride length (m)"), ("step_width", "Step width (m)"),
              ("clearance_cm", "Foot clearance (cm)"), ("place_downwind", "Foot lands downwind of COM (m)"),
              ("duty_factor", "Duty factor"), ("rhythm_break", "Rhythm breaks (share of strides)")]
    fig, axes = plt.subplots(3, 2, figsize=(12, 11), constrained_layout=True, sharex=True)
    for ax, (col, title) in zip(axes.flat, panels):
        for ang, A in st.groupby("angle"):
            g = A.groupby("wind")[col].agg("mean" if col == "rhythm_break" else "median")
            ax.plot(g.index, g.values, color=ANGLE_COLORS[int(ang)], label=ANGLE_LABELS[int(ang)])
        ax.set_title(title, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("Wind speed (m/s)")
    axes.flat[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Gait vs wind speed, walking straight at fixed wind angles (uniform wind, all seeds pooled)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.savefig(out / "gait_walk.png", dpi=130)
    plt.close(fig)


def p_margins(lv, plt, out):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True, sharex="col")
    for col, kind in enumerate(("walk", "stand")):
        k = lv[(lv.kind == kind) & (lv.condition == "uniform") & (lv.waist_deg == 0) & lv.angle.isin([0, 90, 180, -90])]
        for row, (metric, title) in enumerate((("cop_mean", "Mean CoP margin (m)"),
                                               ("xcom_p05", "XCoM margin, 5th percentile (m)"))):
            ax = axes[row, col]
            for ang, A in k.groupby("angle"):
                g = A.groupby("wind")[metric].agg(["mean", "std", "count"])
                g = g[g["count"] >= 3]
                color = ANGLE_COLORS[int(ang)]
                ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=color, alpha=0.15, lw=0)
                ax.plot(g.index, g["mean"], color=color, label=ANGLE_LABELS[int(ang)])
            ax.axhline(0, color=INK2, lw=1)
            ax.set_title(f"{'Walking' if kind == 'walk' else 'Stepping in place'}: {title}", loc="left")
            if row == 1:
                ax.set_xlabel("Wind speed (m/s)")
    axes[0, 0].legend(loc="lower left")
    fig.suptitle("Balance margins vs wind speed - uniform wind, arms down; mean over seeds, band = ±1 SD",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.savefig(out / "margins_vs_wind.png", dpi=130)
    plt.close(fig)


CASE_KEYS = ["kind", "condition", "angle", "turn", "waist_deg", "arms", "model"]


def p_models(s, plt, out):
    """Left-right check: arms down (29-joint), arms bent (29-joint, the training model's arm pose) and
    Unitree's 12-joint training model, walking and stepping in place, steady wind and gusts."""
    w = s[s.kind.isin(["walk", "stand"]) & (s.waist_deg == 0)]
    if w.case_set.nunique() < 2:
        return None
    sets = [("down", "29-joint, arms down", "#2a78d6"), ("bent", "29-joint, arms bent", "#1baf7a"),
            ("12dof", "12-joint training model", "#eb6834")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.6, 1.6, 1]))
    rows = []
    for ax, (kind, cond, title) in zip(axes, (("walk", "uniform", "Walking, steady wind"),
                                             ("walk", "dryden", "Walking, Dryden gusts"),
                                             ("stand", "uniform", "Stepping in place, steady"))):
        angles = [-180, -135, -90, -45, 0, 45, 90, 135, 180] if kind == "walk" else [-180, -90, 0, 90, 180]
        for j, (cs, label, color) in enumerate(sets):
            k = w[(w.kind == kind) & (w.condition == cond) & (w.case_set == cs)]
            if k.empty:
                continue
            g = k.groupby("angle").fall_speed_eff.agg(["mean", "std"])
            for a_, r_ in g.iterrows():
                rows.append(dict(kind=kind, condition=cond, case_set=cs, angle=a_, mean=r_["mean"], sd=r_["std"]))
            if 180 in g.index:
                g.loc[-180] = g.loc[180]
            g = g.reindex(angles).dropna()
            ax.errorbar(g.index + (j - 1) * 3.5, g["mean"], yerr=g["std"], color=color, marker="o", ms=5, capsize=3,
                        lw=1.6, label=label, mec=SURFACE, mew=1.2)
        angle_axis(ax, [-180, -90, 0, 90, 180])
        ax.set_xlabel("Wind comes from (deg, relative to heading)")
        ax.set_title(f"{title}: fell at (m/s)", loc="left")
    axes[0].legend(loc="lower left", fontsize=8.5)
    fig.suptitle("Model check: is the left side-wind weakness the policy or the robot model? (mean ± SD over seeds)",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.savefig(out / "model_check.png", dpi=130)
    plt.close(fig)
    return pd.DataFrame(rows)


def saturation_table(s):
    """Torque saturation per case: share of samples with the requested torque over the limit, over all wind
    levels and in the level before the fatal one (max over left / right), and the peak request."""
    cols = [c for c in s.columns if c.startswith("sat_") or c.startswith("treq_peak_")]
    if not cols:
        return None
    t = s.groupby(CASE_KEYS, dropna=False)[cols].mean().reset_index()
    new = []
    for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"):
        for pre in ("sat_", "sat_pre_", "treq_peak_"):
            t[f"{pre}{j}"] = t[[f"{pre}left_{j}", f"{pre}right_{j}"]].max(axis=1)
            new.append(f"{pre}{j}")
    return t[CASE_KEYS + new]


def p_arms(s, plt, out):
    c = s[s.kind == "circle"]
    if c.arms.nunique() < 2:
        return
    poses = [p for p in ("bent", "down", "out", "up") if p in set(c.arms)]
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for j, (turn, label, color) in enumerate(((0.5, "counter-clockwise", "#2a78d6"), (-0.5, "clockwise", "#eb6834"))):
        for i, p in enumerate(poses):
            v = c[(c.arms == p) & (c.turn == turn)].fall_speed_eff.values
            x = i + (j - 0.5) * 0.3
            ax.scatter(np.full(len(v), x) + np.linspace(-0.05, 0.05, len(v)), v, color=color, s=28,
                       edgecolor=SURFACE, linewidth=1.2, zorder=3, label=label if i == 0 else None)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), color=INK, capsize=4, marker="_", ms=14, zorder=4)
    ax.set_xticks(range(len(poses)))
    ax.set_xticklabels([f"arms {p}" for p in poses])
    ax.set_ylabel("Wind speed of the lap in which it fell (m/s)")
    ax.set_title("4b. Circles (1 m) by arm pose, uniform wind: each seed, mean ± SD", loc="left")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="x", visible=False)
    fig.savefig(out / "circles_arms.png", dpi=130)
    plt.close(fig)


def p_drag_compare(s, ref_suite, plt, out, name="drag_correction", xlabel="Fell at, raw drag model (m/s)",
                   ylabel="Fell at, corrected drag (m/s)", title="Drag correction"):
    """Fall speed per case with the corrected (shielded) drag against the raw drag model."""
    if ref_suite is None or not (ref_suite / "summary.csv").exists():
        return None
    r = load(ref_suite)
    keys = ["kind", "condition", "angle", "turn", "waist_deg"]
    sel = lambda x: x[(x.arms == "down") & (x.model == "29dof")]
    a = sel(s).groupby(keys, dropna=False).fall_speed_eff.agg(["mean", "std"])
    b = sel(r).groupby(keys, dropna=False).fall_speed_eff.agg(["mean", "std"])
    j = a.join(b, lsuffix="_new", rsuffix="_raw", how="inner").reset_index()
    if j.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    kc = {"walk": "#2a78d6", "stand": "#eb6834", "turn": "#1baf7a", "circle": "#eda100"}
    for k, J in j.groupby("kind"):
        ax.errorbar(J.mean_raw, J.mean_new, xerr=J.std_raw, yerr=J.std_new, fmt="o", color=kc.get(k, INK), ms=5,
                    capsize=2, lw=1, label=k, mec=SURFACE, mew=1)
    lo = min(6, j.mean_new.min() - 1, j.mean_raw.min() - 1)
    hi = max(j.mean_new.max(), j.mean_raw.max()) + 1.5
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}: fall speed per case, mean ± SD over seeds\n(dashed line = no change)", loc="left")
    ax.legend(loc="upper left")
    fig.savefig(out / f"{name}.png", dpi=130)
    plt.close(fig)
    j["change"] = j.mean_new - j.mean_raw
    return j


def baseline_table(s, lv):
    """One row per case: fall speed statistics plus gait and balance at fixed wind speeds, averaged
    over seeds. Meant as the no-training baseline a trained policy is compared against."""
    t = (s.groupby(CASE_KEYS, dropna=False)
          .agg(seeds=("id", "count"), fell=("fell", "sum"), fall_mean=("fall_speed_eff", "mean"),
               fall_sd=("fall_speed_eff", "std"), fall_min=("fall_speed_eff", "min"),
               fall_max=("fall_speed_eff", "max"), last_completed_mean=("last_completed_speed", "mean"),
               onset_from_median=("fall_onset_from_deg", "median"),
               rhythm_break_share=("rhythm_breaks", "sum"), strides=("strides", "sum"))
          .reset_index())
    t["rhythm_break_share"] = t.rhythm_break_share / t.strides.clip(lower=1)
    cols = {"lean": "lean", "xcom_p05": "xcom_p05", "cop_mean": "cop_mean", "v_fwd": "v_fwd",
            "heading_err": "heading_err", "level_drift": "drift_per_level", "drag": "drag"}
    for w in (4.0, 8.0, 12.0):
        L = lv[np.isclose(lv.wind, w)]
        g = L.groupby(CASE_KEYS, dropna=False)[[c for c in cols if c in L]].mean()
        g.columns = [f"{cols[c]}_at_{w:g}" for c in g.columns]
        t = t.merge(g.reset_index(), on=CASE_KEYS, how="left")
    return t


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="runs/suite_v4")
    ap.add_argument("--compare", default="", help="suite run with the raw drag model, for comparison")
    ap.add_argument("--compare-torque", default="runs/suite_v3",
                    help="suite run with the older 88 N m hip-roll limit (g1_29dof.xml), for comparison")
    a = ap.parse_args()
    suite = Path(a.suite)
    out = suite / "plots"
    (suite / "tables").mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    _style(plt)
    s_all = load(suite)
    lv_all = level_stats(suite, s_all)
    lv_all.to_csv(suite / "tables" / "levels.csv", index=False)
    t = (s_all.groupby(CASE_KEYS, dropna=False)
          .agg(runs=("id", "count"), fell=("fell", "sum"), mean=("fall_speed_eff", "mean"),
               sd=("fall_speed_eff", "std"), min=("fall_speed_eff", "min"), max=("fall_speed_eff", "max"),
               onset_from=("fall_onset_from_deg", "median"))
          .reset_index())
    t.to_csv(suite / "tables" / "falls_table.csv", index=False)
    bl = baseline_table(s_all, lv_all)
    sat = saturation_table(s_all)
    if sat is not None:
        sat.to_csv(suite / "tables" / "saturation.csv", index=False)
        bl = bl.merge(sat[CASE_KEYS + ["sat_hip_roll", "sat_pre_hip_roll", "treq_peak_hip_roll", "sat_pre_knee",
                                       "sat_pre_ankle_roll"]], on=CASE_KEYS, how="left")
    bl.to_csv(suite / "tables" / "baseline.csv", index=False)
    mc = p_models(s_all, plt, out)
    if mc is not None:
        mc.to_csv(suite / "tables" / "model_check.csv", index=False)
    p_arms(s_all[s_all.model == "29dof"], plt, out)
    if a.compare_torque:
        ct = p_drag_compare(s_all, Path(a.compare_torque), plt, out, name="torque_limit_change",
                            xlabel="Fell at, hip roll limit 88 N m (m/s)",
                            ylabel="Fell at, hip roll limit 139 N m (m/s)", title="Torque limits")
        if ct is not None:
            ct.to_csv(suite / "tables" / "torque_limit_change.csv", index=False)
            print(f"torque limit change: fall speed change mean {ct.change.mean():+.2f} m/s "
                  f"(min {ct.change.min():+.1f}, max {ct.change.max():+.1f}) over {len(ct)} cases")
    cmp = p_drag_compare(s_all, Path(a.compare) if a.compare else None, plt, out)
    if cmp is not None:
        cmp.to_csv(suite / "tables" / "drag_correction.csv", index=False)
        print(f"drag correction: fall speed change mean {cmp.change.mean():+.2f} m/s "
              f"(min {cmp.change.min():+.1f}, max {cmp.change.max():+.1f}) over {len(cmp)} cases")
    s = s_all[(s_all.arms == "down") & (s_all.model == "29dof")].copy()      # remaining plots: 29-joint, arms down
    lv = lv_all[(lv_all.arms == "down") & (lv_all.model == "29dof")].copy()
    p_statue(suite, plt, out)
    p_fall_by_angle(s, plt, out)
    p_turn(suite, s, lv, plt, out)
    p_circles(s, plt, out)
    p_lean(s, plt, out)
    g = p_gusts(suite, s, plt, out)
    ratio = p_log(lv, plt, out)
    p_gait(suite, s, plt, out)
    p_margins(lv, plt, out)
    with pd.option_context("display.width", 220, "display.max_rows", 300, "display.precision", 2):
        print(t.to_string(index=False))
    if g is not None and len(g):
        print(f"\ngust events: {len(g)}; median recovery {g.recovery_s[np.isfinite(g.recovery_s)].median():.2f} s; "
              f"{100 * g.fell_after.mean():.1f}% followed by a fall")
    if ratio:
        print(f"uniform / log drag ratio (mean over speeds >= 2 m/s): {ratio:.2f}")
    print(f"plots -> {out}")


if __name__ == "__main__":
    main()

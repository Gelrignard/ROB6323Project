"""Round-3 presentation charts -> round3_results/presentation/.

    python rl/r3_charts.py [--sac <sac_style dir>] [--ppo-summary <contract summary.csv>]

1 fall_speed_baseline_vs_ppo.png  baseline (no training) vs PPO-final, 4 directions, steady and gusts
2 sac_style_survival.png          PPO-final survival / strict pass vs wind speed (10 m reference), SAC alongside
3 drag_models_cd.png              whole-robot Cd on the silhouette by heading, per drag model
4 fall_causes.png                 fall causes by condition, baseline and PPO-final
"""
import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R3 = ROOT / "round3_results"
OUT = R3 / "presentation"
INK, INK2, RULE, SURF = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
DIRS = [(0, "Headwind"), (90, "From left"), (180, "Tailwind"), (-90, "From right")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": RULE, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK})


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(axis="y", color=RULE, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def bar_chart(ppo_summary):
    base = pd.read_csv(ROOT / "runs" / "suite_v4" / "tables" / "falls_table.csv")
    base = base[(base.kind == "walk") & (base.arms.fillna("down") == "down") & (base.model.fillna("29dof") == "29dof")
                & (base.waist_deg.fillna(0) == 0)]
    ppo = pd.read_csv(ppo_summary)
    ppo = ppo[ppo.task == "walk"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True, facecolor=SURF)
    for ax, (bc, pc, title) in zip(axes, (("uniform", "steady", "Steady wind"), ("dryden", "gusts", "Dryden gusts"))):
        style(ax)
        x = np.arange(len(DIRS))
        bm = [base[(base.condition == bc) & (base.angle == (d if d != 180 else 180))]["mean"].iloc[0] for d, _ in DIRS]
        bs = [base[(base.condition == bc) & (base.angle == d)]["sd"].iloc[0] for d, _ in DIRS]
        pm = [ppo[(ppo.condition == pc) & (ppo.wind_from_deg == d)].fall_speed_mean.iloc[0] for d, _ in DIRS]
        ps = [ppo[(ppo.condition == pc) & (ppo.wind_from_deg == d)].fall_speed_sd.iloc[0] for d, _ in DIRS]
        ax.bar(x - 0.2, bm, 0.38, yerr=bs, color=BLUE, label="Baseline: pretrained policy, no training",
               error_kw=dict(ecolor=INK2, lw=1, capsize=3), edgecolor=SURF, linewidth=1.5)
        ax.bar(x + 0.2, pm, 0.38, yerr=ps, color=ORANGE, label="PPO-final (wind-trained)",
               error_kw=dict(ecolor=INK2, lw=1, capsize=3), edgecolor=SURF, linewidth=1.5)
        for xi, (b_, p_, bsd, psd) in enumerate(zip(bm, pm, bs, ps)):
            ax.text(xi - 0.2, b_ + bsd + 0.4, f"{b_:.1f}", ha="center", fontsize=9, color=INK)
            ax.text(xi + 0.2, p_ + psd + 0.4, f"{p_:.1f}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(x, [n for _, n in DIRS])
        ax.set_title(title, loc="left", fontsize=12)
    axes[0].set_ylabel("Fall wind speed at 1 m (m/s), mean ± SD, 5 seeds")
    axes[0].set_ylim(0, 27)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=2,
               frameon=False, fontsize=9.5)
    fig.suptitle("Wind speed at which the G1 falls while walking: baseline vs. PPO-final", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, -0.16, "Baseline: Unitree pretrained policy, MuJoCo CPU, heading controller (assisted), 0.5 m/s. "
             "PPO-final: Playground G1 in MJX, constant 0.6 m/s command (unassisted). Same shielded drag model.",
             fontsize=8, color=INK2)
    fig.savefig(OUT / "fall_speed_baseline_vs_ppo.png", dpi=150, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)


def sac_chart(sac_dir):
    t = pd.read_csv(Path(sac_dir) / "table_walk.csv")
    sac_u10 = [36, 38, 40, 42, 43]
    sac_strict = [160, 158, 154, 133, 113]
    sac_surv = [160, 160, 160, 157, 156]
    fig, ax = plt.subplots(figsize=(10, 4.6), constrained_layout=True, facecolor=SURF)
    style(ax)
    ax.plot(t.speed_10m_ref, t.survived / t.runs * 100, color=ORANGE, lw=2, marker="o", ms=7, mec=SURF, mew=1.5,
            label="PPO-final: survived 20 s")
    ax.plot(t.speed_10m_ref, t.strict / t.runs * 100, color=ORANGE, lw=2, ls="--", marker="s", ms=7, mec=SURF, mew=1.5,
            label="PPO-final: strict pass")
    ax.plot(sac_u10, np.array(sac_surv) / 1.6, color=BLUE, lw=2, marker="o", ms=7, mec=SURF, mew=1.5,
            label="SAC: survived (different drag model, with helper controllers)")
    ax.plot(sac_u10, np.array(sac_strict) / 1.6, color=BLUE, lw=2, ls="--", marker="s", ms=7, mec=SURF, mew=1.5,
            label="SAC: strict pass (different drag model, with helper controllers)")
    ax.annotate("SAC: 160/160 strict\nthrough 36 m/s", (36, 100), xytext=(24, 75), fontsize=8, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlabel("Wind speed, 10 m reference (m/s)  [PPO: u(1 m) / 0.72]")
    ax.set_ylabel("Runs (% of 160)")
    ax.set_ylim(-3, 105)
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    ax.set_title("SAC-style 20 s fixed-wind test: survival and strict pass vs. wind speed", loc="left", fontsize=12,
                 fontweight="bold")
    sec = ax.secondary_xaxis("top", functions=(lambda x: x * 0.72, lambda x: x / 0.72))
    sec.set_xlabel("Wind speed at 1 m (m/s)")
    fig.text(0.01, -0.05, "Not like for like: SAC uses its wake drag model (about 25% less load head-on and diagonally; "
             "equivalent shielded-drag speed about 0.75x theirs, docs/drag_crosscheck.md), OU/sinusoidal 15% gusts and helper "
             "controllers.\nPPO: shielded drag, Dryden gusts (sigma 0.196 x mean), wind at full strength from t = 0, "
             "goal 100 m straight ahead, no helpers. PPO strict failures are mainly final lateral error > 0.5 m.",
             fontsize=8, color=INK2)
    fig.savefig(OUT / "sac_style_survival.png", dpi=150, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)


def drag_chart():
    r = pd.read_csv(R3 / "earlier" / "drag_crosscheck" / "results.csv")
    fig, ax = plt.subplots(figsize=(10, 4.4), constrained_layout=True, facecolor=SURF)
    style(ax)
    ax.axhspan(1.0, 1.3, color="#f0efec", zorder=0, label="Textbook range, Cd 1.0-1.3")
    models = [("shielded", "Shielded per-part (MuJoCo baseline / PPO)", ORANGE),
              ("surface", "Surface pressure (DIAL-MPC)", BLUE),
              ("sac_wake", "Wake model (new SAC)", AQUA),
              ("sac_torso", "Torso drag CdA 0.43 (old SAC)", YELLOW),
              ("lumped", "Lumped torso (sim_env default)", MAGENTA)]
    for m, lab, col in models:
        k = r[(r.model == m) & (r.pose.isin(["stand", "4-pose mean"]))].sort_values("heading")
        h = list(k.heading) + [360]
        cd = list(k.Cd) + [k.Cd.iloc[0]]
        ax.plot(h, cd, color=col, lw=2, marker="o", ms=7, mec=SURF, mew=1.5, label=lab)
    ax.set_xticks(range(0, 361, 45), ["0\nhead", "45", "90\nleft", "135", "180\ntail", "225", "270\nright", "315",
                                      "360"])
    ax.set_xlabel("Wind comes from (deg, robot frame)")
    ax.set_ylabel("Whole-robot Cd on the silhouette")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=2)
    ax.set_title("Drag models compared on one robot (sim_env G1, standing, 20 m/s)", loc="left", fontsize=12,
                 fontweight="bold")
    fig.savefig(OUT / "drag_models_cd.png", dpi=150, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)


def causes_chart():
    cols = {"tipping": BLUE, "tripping": ORANGE, "feet_crossing": YELLOW, "torque_saturation": AQUA,
            "foot_sliding": MAGENTA}
    names = {"tipping": "Tipping", "tripping": "Tripping (leg contact)", "feet_crossing": "Feet crossing (no contact "
             "sensor; likely trip)", "torque_saturation": "Ankle torque saturation", "foot_sliding": "Foot sliding"}
    b = pd.read_csv(R3 / "earlier" / "failure_analysis" / "baseline_falls.csv")
    p = pd.read_csv(R3 / "earlier" / "failure_analysis" / "ppo_v7_falls.csv")
    p = p[p.log.str.startswith("walk")]
    lab = {"+0": "Head", "+90": "Left", "+180": "Tail", "-90": "Right"}
    groups = []
    for df, who in ((b, "Baseline"), (p, "PPO-final")):
        df = df.copy()
        df["dir"] = df.log.str.extract(r"_a([+-]\d+)_")[0]
        for d in ("+0", "+90", "+180", "-90"):
            groups.append((f"{who}\n{lab[d]}", df[df.dir == d].cause.value_counts()))
    fig, ax = plt.subplots(figsize=(11, 4.4), constrained_layout=True, facecolor=SURF)
    style(ax)
    x = np.arange(len(groups))
    bottom = np.zeros(len(groups))
    for c, col in cols.items():
        v = np.array([g.get(c, 0) for _, g in groups], float)
        if v.sum() == 0:
            continue
        ax.bar(x, v, 0.7, bottom=bottom, color=col, label=names[c], edgecolor=SURF, linewidth=2)
        bottom += v
    ax.axvline(3.5, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(x, [g for g, _ in groups], fontsize=9)
    ax.set_ylabel("Falls (10 runs per direction: steady + gusts, 5 seeds)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=False, fontsize=9)
    ax.set_title("How the robot falls while walking: cause in the last second before the fall", loc="left",
                 fontsize=12, fontweight="bold")
    fig.savefig(OUT / "fall_causes.png", dpi=150, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sac", default=None)
    ap.add_argument("--ppo-summary", default=str(ROOT / "results" / "contract_eval_v7_090M" / "summary.csv"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bar_chart(a.ppo_summary)
    drag_chart()
    causes_chart()
    if a.sac:
        sac_chart(a.sac)
    print("->", OUT)

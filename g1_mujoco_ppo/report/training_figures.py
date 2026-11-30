"""Figures and numbers for the report's training section (Section 4).

Reads runs_rl_results/eval_summary.csv, the play_*.json gait checks of the best checkpoint and
runs_rl_results/drag_verification.json; writes report/figures/training_curves.png and report/training_stats.json.
(The video frame strip report/figures/v4_frames.png is cut from the 10 m/s video with ffmpeg.)

    python report/training_figures.py
"""
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "runs_rl_results"
VID = ROOT / "runs_rl_videos" / "20261121-141429-stage1_v4_warm"
FIG = ROOT / "report" / "figures"
INK, INK2, RULE, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"
RUNS = [("stage1_200M", "v1: from scratch", "#2a78d6"),
        ("stage1_v2_track", "v2: + velocity command", "#eb6834"),
        ("stage1_v3_walkcmd", "v3: + walk while turning", "#1baf7a"),
        ("stage1_v4_warm", "v4: from stage-0 walker", "#eda100")]


def main():
    ev = pd.read_csv(RES / "eval_summary.csv")
    ev["name"] = ev.run.str[16:]
    ev = ev[ev.name.isin([r for r, _, _ in RUNS])].drop_duplicates(["name", "step"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": RULE,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True, facecolor=SURFACE)
    panels = [("eval_len_s", "Time before falling or timeout (s)"), ("eval_dist_left_m", "Distance left to the goal (m)"),
              ("eval_success", "Goals reached (%)")]
    for ax, (col, title) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=RULE, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        for name, label, color in RUNS:
            k = ev[ev.name == name].sort_values("step")
            y = k[col] * (100 if col == "eval_success" else 1)
            ax.plot(k.step / 1e6, y, color=color, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, label=label)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Training steps in the run (millions)")
    axes[1].set_ylim(10, 22)
    axes[2].legend(loc="center right", frameon=False, fontsize=8.5)
    fig.savefig(FIG / "training_curves.png", dpi=150, facecolor=SURFACE)

    play = {}
    for lv in (0, 10, 15):
        e = json.loads((VID / f"play_000020070400_wind{lv}.json").read_text())["episodes"]
        n = len(e)
        play[str(lv)] = dict(
            n=n, reached=sum(x["outcome"] == "reached" for x in e), fell=sum(x["outcome"] == "fell" for x in e),
            running=sum(x["outcome"] == "running" for x in e),
            td_min=min(x["touchdowns_per_s"] for x in e), td_max=max(x["touchdowns_per_s"] for x in e),
            short_min=min(x["short_phase_share"] for x in e), short_max=max(x["short_phase_share"] for x in e),
            closed_min=min(x["closed"] for x in e), closed_max=max(x["closed"] for x in e),
            fell_after=sorted(x["seconds"] for x in e if x["outcome"] == "fell"),
            near_miss=sum(x["outcome"] == "running" and x["start_dist"] - x["closed"] < 0.6 for x in e))
    dv = json.loads((ROOT / "runs_rl_results" / "drag_verification.json").read_text())
    runs = {}
    for name, label, _ in RUNS:
        k = ev[ev.name == name].sort_values("step")
        last = k.iloc[-1]
        runs[name] = dict(label=label, steps_m=round(last.step / 1e6), success=float(last.eval_success),
                          fall=float(last.eval_fall), len_s=float(last.eval_len_s), dist_left=float(last.eval_dist_left_m),
                          start_len_s=float(k.iloc[0].eval_len_s))
    out = dict(play=play, drag=dv, runs=runs)
    (ROOT / "report" / "training_stats.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["runs"], indent=1))
    print(json.dumps(play, indent=1))


if __name__ == "__main__":
    main()

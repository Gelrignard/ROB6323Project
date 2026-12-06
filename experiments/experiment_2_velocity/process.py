"""Measure signed forward walking speed from the shared wind sweep recordings."""

import argparse
import csv
from pathlib import Path
from statistics import fmean

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from experiments.wind_sweep.protocol import (
    DEFAULT_DATA,
    DEFAULT_RESULTS,
    METHODS,
    WINDOW_END_S,
    WINDOW_START_S,
    load_episodes,
    method_levels,
    read_frames,
    staged_file,
    write_csv,
)


TRIAL_FIELDS = (
    "method", "wind_mps", "episode", "status", "reason", "elapsed_s",
    "scoring_status", "scoring_reason", "x_start_m", "x_end_m", "forward_velocity_mps",
)
LEVEL_FIELDS = (
    "method", "wind_mps", "n_recorded", "n_passed", "n_failed", "n_error",
    "n_scored", "n_unscored_passed", "mean_forward_velocity_mps",
)


def score_trial(episode):
    row = dict.fromkeys(TRIAL_FIELDS, None)
    row.update(method=episode.method, wind_mps=episode.wind_mps,
               episode=episode.episode, status=episode.status, reason=episode.reason,
               elapsed_s=episode.elapsed_s, scoring_status="excluded")
    if episode.status != "passed":
        return row

    try:
        frames = read_frames(episode)
        times = np.asarray([float(frame["time_s"]) for frame in frames])
        # Accept floating-point accumulation at exactly a protocol boundary.
        # A partial window is never extended using an assumed velocity.
        if (not len(times) or times[0] > WINDOW_START_S + 1e-9
                or times[-1] < WINDOW_END_S - 1e-9):
            raise ValueError(f"frames must cover {WINDOW_START_S:g} to {WINDOW_END_S:g} s")
        if any(not frame.get("x_m") for frame in frames):
            raise ValueError("missing x_m in recording")
        positions = [float(frame["x_m"]) for frame in frames]
        start, end = np.interp([WINDOW_START_S, WINDOW_END_S], times, positions)
    except (ValueError, OSError, KeyError, csv.Error) as exc:
        row.update(scoring_status="error", scoring_reason=str(exc))
        return row

    row.update(scoring_status="scored", x_start_m=start, x_end_m=end,
               forward_velocity_mps=(end - start) / (WINDOW_END_S - WINDOW_START_S))
    return row


def summarize(method, speed, rows):
    velocities = [row["forward_velocity_mps"] for row in rows
                  if row["scoring_status"] == "scored"]
    n_passed = sum(row["status"] == "passed" for row in rows)
    return {
        "method": method, "wind_mps": speed, "n_recorded": len(rows),
        "n_passed": n_passed, "n_failed": sum(row["status"] == "failed" for row in rows),
        "n_error": sum(row["status"] == "error" for row in rows),
        "n_scored": len(velocities), "n_unscored_passed": n_passed - len(velocities),
        "mean_forward_velocity_mps": fmean(velocities) if velocities else None,
    }


def plot_velocity(levels, path):
    fig = Figure(figsize=(8, 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    styles = {
        "dial_mpc": ("DIAL-MPC", "#0072B2", "o"),
        "current_mpc": ("Current MPC", "#D55E00", "s"),
        "ppo": ("PPO", "#009E73", "^"),
        "sac": ("SAC", "#8B5299", "D"),
    }
    for method in METHODS:
        label, color, marker = styles[method]
        rows = [row for row in levels if row["method"] == method]
        # NaNs break the line at missing levels and at levels with no scored pass.
        ax.plot([row["wind_mps"] for row in rows],
                [row["mean_forward_velocity_mps"] if row["n_scored"] else np.nan
                 for row in rows], marker=marker, color=color, label=label)
    ax.axhline(0, color="0.65", linewidth=0.8, zorder=0)
    ax.set(title=f"Forward walking speed from {WINDOW_START_S:g} to {WINDOW_END_S:g} s",
           xlabel="Wind speed (m/s)", ylabel="Mean forward velocity (m/s)")
    speeds = sorted({row["wind_mps"] for row in levels})
    if len(speeds) <= 18:
        ax.set_xticks(speeds)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncols=2)
    if not any(row["n_scored"] for row in levels):
        ax.text(0.5, 0.35, "No scored episodes", transform=ax.transAxes, ha="center")
    with staged_file(path) as staged:
        fig.savefig(staged, dpi=160)


def process(data, output):
    trials, levels = [], []
    for method, speed, episodes in method_levels(load_episodes(data)):
        rows = [score_trial(episode) for episode in episodes]
        trials.extend(rows)
        levels.append(summarize(method, speed, rows))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "trials.csv", TRIAL_FIELDS, trials)
    write_csv(output / "levels.csv", LEVEL_FIELDS, levels)
    plot_velocity(levels, output / "forward_velocity_vs_wind.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS / "experiment_2_velocity")
    args = parser.parse_args()
    process(args.data, args.output)
    print(f"Velocity tables and plot written to {args.output}")


if __name__ == "__main__":
    main()

"""Plot the planned CoM previews and physically executed pelvis path from a steering run."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
import numpy as np


def plot_steering(directory, output):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    metadata = summary["controller_metadata"]
    if metadata.get("reference_mode") != "goal_steering":
        raise ValueError(f"{directory} is not a goal-steering recording")
    plans = json.loads((directory / "planner.json").read_text(encoding="utf-8"))
    with np.load(directory / "trajectory.npz") as log:
        pelvis = log["qpos"][:, :2].copy()
        duration = float(log["time"][-1] - log["time"][0])
    origin = pelvis[0].copy()
    pelvis -= origin
    goal = np.asarray(metadata["goal_xy_m"]) - origin

    fig, ax = plt.subplots(figsize=(7.5, 5.0), layout="constrained")
    previews = []
    next_preview = -np.inf
    step_duration = metadata["reference"]["step_duration_s"]
    for plan in plans:
        if plan["time_s"] >= next_preview and "planned_com_xy_m" in plan:
            previews.append(np.asarray(plan["planned_com_xy_m"]) - origin)
            next_preview = plan["time_s"] + step_duration
    if previews:
        ax.add_collection(LineCollection(previews, colors="#9b6eaf", linewidths=2.2,
                                          label="Planned CoM previews"))
    ax.plot(*pelvis.T, color="#006b75", linewidth=2, label="Actual pelvis path")
    ax.scatter(*pelvis[0], s=40, color="#25394d", zorder=4, label="Start")
    ax.scatter(*pelvis[-1], s=55, marker="x", color="#006b75", zorder=5, label="Final sample")
    ax.add_patch(Circle(goal, metadata["goal_radius_m"], facecolor="#f6d7a8",
                        edgecolor="#975900", alpha=.75, label="Goal disk"))
    ax.autoscale_view()
    ax.margins(.12)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=.22)
    ax.set(xlabel="World x from start (m)", ylabel="World y from start (m)",
           title=f"G1 ground trajectory · {summary['scenario']} · {duration:.2f} s")
    ax.legend(loc="best", fontsize=8)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Recorded goal-steering case")
    parser.add_argument("--output", type=Path, help="Defaults to ground_trajectory.png in the case directory")
    args = parser.parse_args()
    plot_steering(args.directory, args.output or args.directory / "ground_trajectory.png")


if __name__ == "__main__":
    main()

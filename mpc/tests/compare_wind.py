"""Replay and plot paired DIAL-MPC episodes under the same physical wind."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from mpc.render import _font
from mpc.trials import OUTPUT_ROOT, REPO, output_dir


WIDTH, HEIGHT = 640, 432
FPS = 25
FINAL_HOLD_S = 1.5
BACKGROUND = (19, 32, 44)
TEXT = (245, 248, 251)
MUTED = (187, 202, 212)
FALL = (255, 178, 124)

POINT_GOAL_TASKS = {"point_goal_short": "short", "point_goal_long": "long"}
STUDIES = {"six_wind": ("original", "six_wind"), "feedback_force": ("six_wind", "feedback_force"),
           "force_steering": ("legacy", "feedback_force"),
           **{study: ("baseline", "feedback_force") for study in POINT_GOAL_TASKS}}
STEERING_ARCHIVES = {
    .25: OUTPUT_ROOT / "steering_validation" / "straight_mild" / "tornado",
    .50: REPO / "outputs/experiments/dial_mpc/validation_runs/scale_0.5/seed_7/tornado",
    1.: OUTPUT_ROOT / "steering_validation" / "straight_wind" / "tornado",
}
PREDICTIONS = {"original": "none", "baseline": "none", "legacy": "none", "six_wind": "six_hypotheses",
               "feedback_force": "feedback_force"}
LABELS = {
    "none": ("Legacy goal steering", "Zero-wind prediction"),
    "six_hypotheses": ("Six-wind DIAL-MPC", "Wind sampled independently of robot motion"),
    "feedback_force": ("Force-observer DIAL-MPC", "Force estimated from motion and the last action"),
}
PATH_STYLES = {"none": ("#006b7a", "-"), "six_hypotheses": ("#ad4b24", "--"),
               "feedback_force": ("#445ca9", "-")}


def paired_cases(root, study="six_wind"):
    if study in POINT_GOAL_TASKS:
        from .point_goal_rollouts import check_pair
        check_pair(root, STUDIES[study])
    cases = []
    for name in STUDIES[study]:
        prediction = PREDICTIONS[name]
        directory = root / name / "tornado"
        if study == "force_steering" and name == "legacy" and not directory.exists():
            directory = root / "baseline" / "tornado"  # Earlier paired runs used this folder name.
            if not directory.exists():
                observed = json.loads((root / "feedback_force/tornado/summary.json").read_text(encoding="utf-8"))
                directory = STEERING_ARCHIVES[observed["wind_scale"]]
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        metadata = summary["controller_metadata"]
        if metadata["wind_prediction"] != prediction or metadata["external_load_access"] != "none":
            raise ValueError(f"Expected {prediction} predictions with no external load observation")
        if study == "force_steering" and metadata.get("reference_mode") != "goal_steering":
            raise ValueError(f"Expected a goal-steering controller at {directory}")
        cases.append((directory, summary))
    for key in ("scenario", "seed", "wind_scale", "wind_field", "wind_config", "goal_xy_m",
                "goal_radius_m", "initial_qpos", "requested_duration_s", "physics_dt_s",
                "control_dt_s", "drag_model", "surface_model"):
        if cases[0][1][key] != cases[1][1][key]:
            raise ValueError(f"Compared episodes have different {key}")
    schedules = [summary["disturbances"] for _, summary in cases]
    if schedules[0] != schedules[1]:
        # The archived quarter-strength run stored a nonzero strength for a
        # disabled pulse generator. Verify no pulses were scheduled or applied.
        for (directory, _), schedule in zip(cases, schedules):
            if (not schedule or schedule["config"]["enabled"] or schedule["events"]):
                raise ValueError("Compared episodes have different disturbance schedules")
            with np.load(directory / "trajectory.npz") as log:
                if any(log[key].any() for key in ("disturbance_body_forces_N", "disturbance_body_torques_Nm",
                                                  "disturbance_joint_torques_Nm")):
                    raise ValueError("Compared episodes recorded injected loads under different schedules")
    return cases


def controller_label(summary, study):
    prediction = summary["controller_metadata"]["wind_prediction"]
    if study in POINT_GOAL_TASKS:
        return "Zero-load point-goal MPC" if prediction == "none" else "Force-observer point-goal MPC"
    if study == "force_steering":
        return "Legacy goal-steering MPC" if prediction == "none" else "Force-observer steering MPC"
    return LABELS[prediction][0]


class Replay:
    """Load only the state arrays needed to display a saved physical episode."""

    def __init__(self, directory, summary, stack, show_goal=False):
        self.summary = summary
        self.show_goal = show_goal
        with np.load(directory / "trajectory.npz") as recording:
            self.time = recording["time"]
            self.qpos = recording["qpos"]
            self.goal_distance = recording["goal_distance_m"]
        self.end = float(self.time[-1])
        self.model = mujoco.MjModel.from_binary_path(str(directory / "model.mjb"))
        self.data = mujoco.MjData(self.model)
        self.renderer = stack.enter_context(mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH))
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 130, -14, 2.5
        self.last_index, self.last_image = None, None

    def frame_at(self, t):
        i = max(0, int(np.searchsorted(self.time, t + 1e-9, side="right")) - 1)
        if i != self.last_index:
            self.data.qpos[:] = self.qpos[i]
            self.data.time = self.time[i]
            mujoco.mj_forward(self.model, self.data)
            self.camera.lookat[:] = [*self.qpos[i, :2], .68]
            self.renderer.update_scene(self.data, camera=self.camera)
            if self.show_goal:
                # A replay-only floor marker for the recorded physical goal.
                scene = self.renderer.scene
                mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    np.array([self.summary["goal_radius_m"], .001, 0.]),
                                    np.array([*self.summary["goal_xy_m"], .002]), np.eye(3).ravel(),
                                    np.array([.98, .75, .22, .8], dtype=np.float32))
                scene.ngeom += 1
            self.last_image = Image.fromarray(self.renderer.render())
            self.last_index = i
        return self.last_image, i

    def status(self, t):
        if t < self.end - 1e-9:
            return "", MUTED
        reason = self.summary["failure_reason"]
        if reason == "pelvis_height_or_tilt_limit":
            label = "Fall detected"
        elif reason == "left_test_region":
            label = "Left arena"
        elif reason:
            label = "Episode failed"
        else:
            label = "Episode completed"
        return f"{label} at {self.end:.2f} s   |   final pose held", FALL if reason else MUTED


def render_comparison(directory, study="six_wind"):
    root = output_dir(directory)
    output = root / "walking.mp4"
    if output.exists():
        raise FileExistsError(f"Comparison already exists at {output}")
    show_goal = study in POINT_GOAL_TASKS or study == "force_steering"
    with ExitStack() as stack:
        runs = [Replay(directory, summary, stack, show_goal=show_goal) for directory, summary in paired_cases(root, study)]
        baseline = runs[0].summary
        duration = max(run.end for run in runs)
        last_index = int(np.ceil(duration * FPS - 1e-9))
        goal_length = np.linalg.norm(baseline["goal_offset_xy_m"])
        goal_description = (f"Gold goal disk {goal_length:g} m from start, radius {baseline['goal_radius_m']:.2f} m" if show_goal
                            else f"{goal_length:g} m goal")
        subtitle = (f"{goal_description}     |     Vortex scale {baseline['wind_scale']:g}"
                    f"     |     Seed {baseline['seed']}")
        selection = {"weighted_mean": "cost-weighted action", "best_sample": "lowest-cost candidate"}
        with TemporaryDirectory(dir=root) as tmp:
            video = Path(tmp) / output.name
            with imageio.get_writer(video, fps=FPS, codec="libx264", quality=8, macro_block_size=16,
                                    ffmpeg_params=["-threads", "2"]) as writer:
                for index in range(last_index + 1 + round(FINAL_HOLD_S * FPS)):
                    t = min(index / FPS, duration)
                    canvas = Image.new("RGB", (2 * WIDTH, 656 if show_goal else 624), BACKGROUND)
                    draw = ImageDraw.Draw(canvas)
                    draw.text((18, 8), "G1 walking under vortex wind", font=_font(27), fill=TEXT)
                    draw.text((18, 46), subtitle, font=_font(18), fill=MUTED)
                    draw.text((2 * WIDTH - 18, 16), f"Simulation time   {t:.2f} s",
                              font=_font(23), anchor="rt", fill=TEXT)
                    for side, run in enumerate(runs):
                        x = side * WIDTH
                        metadata = run.summary["controller_metadata"]
                        title = controller_label(run.summary, study)
                        _, prediction = LABELS[metadata["wind_prediction"]]
                        draw.text((x + 18, 69), title, font=_font(25), fill=TEXT)
                        method = metadata.get("action_selection", "weighted_mean")
                        draw.text((x + 18, 100), f"{prediction}   |   {selection[method]}",
                                  font=_font(17), fill=MUTED)
                        frame, i = run.frame_at(t)
                        canvas.paste(frame, (x, 123))
                        metrics = (f"Goal distance   {run.goal_distance[i]:.2f} m"
                                   f"      Pelvis height   {run.qpos[i, 2]:.2f} m")
                        draw.text((x + 18, 558), metrics, font=_font(20), fill=TEXT)
                        status, color = run.status(t)
                        if show_goal:
                            entry = run.summary["first_upright_goal_entry_s"]
                            if entry is not None and run.time[i] >= entry - 1e-9:
                                where = "inside" if run.goal_distance[i] <= run.summary["goal_radius_m"] else "outside"
                                goal_status = f"First upright entry   {entry:.2f} s     |     Pelvis {where} goal disk"
                            else:
                                goal_status = "No upright goal entry yet" if t < run.end - 1e-9 else "No upright goal entry"
                            draw.text((x + 18, 590), goal_status, font=_font(18), fill=TEXT)
                            if t >= run.end - 1e-9 and not run.summary["failure_reason"]:
                                status = f"Upright at {run.end:.2f} s cutoff   |   final pose held"
                        draw.text((x + 18, 621 if show_goal else 589), status, font=_font(19), fill=color)
                    draw.line((WIDTH, 75, WIDTH, canvas.height), fill=(142, 161, 171), width=2)
                    writer.append_data(np.asarray(canvas))
            video.rename(output)
    return output


def plot_ground_paths(directory, study="six_wind"):
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Rectangle

    root = output_dir(directory)
    cases = paired_cases(root, study)
    if study in POINT_GOAL_TASKS or study == "force_steering":
        return plot_goal_comparison(cases, root / "ground_paths.png", study)
    first = cases[0][1]
    start = np.asarray(first["initial_qpos"][:2])
    goal = np.asarray(first["goal_xy_m"]) - start
    radius = first["goal_radius_m"]
    fig = Figure(figsize=(10.4, 4.3), layout="constrained")
    overview, detail = fig.subplots(1, 2, width_ratios=(1.6, 1))
    fig.suptitle(f"G1 pelvis paths in vortex wind  ·  scale {first['wind_scale']:g}, seed {first['seed']}",
                 fontsize=16, fontweight="bold")
    all_paths = []
    for path, summary in cases:
        prediction = summary["controller_metadata"]["wind_prediction"]
        label, _ = LABELS[prediction]
        color, style = PATH_STYLES[prediction]
        with np.load(path / "trajectory.npz") as recording:
            xy = recording["qpos"][:, :2] - start
            end_s = recording["time"][-1]
        all_paths.append(xy)
        for ax in (overview, detail):
            ax.plot(*xy.T, color=color, linestyle=style, linewidth=2.4, label=label)
            ax.plot(*xy[-1], marker="x", color=color, markersize=8, markeredgewidth=2, zorder=4)
        detail.annotate(f"{end_s:.2f} s", xy[-1], xytext=(7, 4), textcoords="offset points",
                        color=color, fontsize=10, fontweight="bold")
    for ax in (overview, detail):
        ax.scatter(0, 0, marker="o", s=38, facecolor="white", edgecolor="#273642", zorder=5, label="Start")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(color="#e2e6e8", linewidth=.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("World x from start (m)")
        ax.set_ylabel("World y from start (m)")
        ax.spines[["top", "right"]].set_visible(False)
    xy = np.concatenate(all_paths)
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    half_span = max(.15, .62 * np.ptp(xy, axis=0).max())
    lower, upper = center - half_span, center + half_span
    detail.set_aspect("equal", adjustable="box")
    detail.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), title="Recorded paths and termination times")
    overview.add_patch(Rectangle(lower, *(upper - lower), fill=False, edgecolor="#838e94",
                                 linewidth=1, linestyle=":"))
    overview.add_patch(Circle(goal, radius, facecolor="#ead799", edgecolor="#736026", linewidth=1.5))
    overview.annotate("Goal", goal, xytext=(0, 10), textcoords="offset points",
                      ha="center", fontsize=10, fontweight="bold")
    overview.margins(x=.08, y=.15)
    overview.set_title("Goal and start region")
    overview.legend(loc="lower center", ncols=2, frameon=True, framealpha=.95, fontsize=9)
    output = root / "ground_paths.png"
    fig.savefig(output, dpi=160)
    return output


def plot_goal_comparison(cases, output, study):
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle

    first = cases[0][1]
    start = np.asarray(first["initial_qpos"][:2])
    goal = np.asarray(first["goal_xy_m"]) - start
    radius = first["goal_radius_m"]
    fig = Figure(figsize=(10.4, 4.6), layout="constrained")
    path_ax, distance_ax = fig.subplots(1, 2, width_ratios=(1, 1.15))
    fig.suptitle(f"G1 walking to a {np.linalg.norm(goal):g} m goal  ·  vortex scale {first['wind_scale']:g}, seed {first['seed']}",
                 fontsize=15, fontweight="bold")
    path_ax.add_patch(Circle(goal, radius, facecolor="#f6e6a7", edgecolor="#8e7731", label="Goal disk"))
    any_entry = any(summary["first_upright_goal_entry_s"] is not None for _, summary in cases)
    for directory, summary in cases:
        color, style = PATH_STYLES[summary["controller_metadata"]["wind_prediction"]]
        with np.load(directory / "trajectory.npz") as recorded:
            xy = recorded["qpos"][:, :2] - start
            t = recorded["time"]
            distance = recorded["goal_distance_m"]
        path_ax.plot(*xy.T, color=color, linestyle=style, lw=2, label=controller_label(summary, study))
        distance_ax.plot(t, distance, color=color, linestyle=style, lw=2)
        for ax, end in ((path_ax, xy[-1]), (distance_ax, (t[-1], distance[-1]))):
            ax.plot(*end, marker="x", color=color, markersize=7, markeredgewidth=1.8)
        entry = summary["first_upright_goal_entry_s"]
        if entry is not None:
            i = int(np.argmin(abs(t - entry)))
            distance_ax.plot(t[i], distance[i], marker="o", markersize=6, color=color,
                             markeredgecolor="white")
    path_ax.scatter(0, 0, marker="o", facecolor="white", edgecolor="#273642", zorder=5, label="Start")
    path_ax.set(xlabel="World x from start (m)", ylabel="World y from start (m)", title="Recorded pelvis paths")
    path_ax.set_aspect("equal", adjustable="datalim")
    distance_ax.set(xlabel="Simulation time (s)", ylabel="Pelvis distance to goal center (m)",
                    title="Goal distance through episode end" if any_entry else "Goal distance · neither entered the disk")
    if any_entry:
        distance_ax.axhspan(0, radius, facecolor="#f6e6a7", zorder=0)
        distance_ax.axhline(radius, color="#8e7731", linewidth=1, zorder=1)
        distance_ax.set_ylim(bottom=0)
        distance_ax.plot([], [], linestyle="none", marker="o", color="#555", label="First upright entry")
    distance_ax.plot([], [], linestyle="none", marker="x", color="#555", label="Final sample")
    distance_ax.legend(loc="best", fontsize=9)
    handles, labels = path_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=9)
    for ax in (path_ax, distance_ax):
        ax.grid(color="#e2e6e8", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=160)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, default="six_wind",
                        help="Choose the controller pair and default experiment directory")
    parser.add_argument("--directory", type=Path, help="Override the selected study's recording directory")
    parser.add_argument("--wind-scale", type=float, choices=tuple(STEERING_ARCHIVES),
                        help="Select the force_steering study's wind scale (default 0.25)")
    parser.add_argument("--plot-only", action="store_true", help="Generate the ground-path figure from recordings")
    args = parser.parse_args()
    default_directory = (OUTPUT_ROOT / "point_goal_rollouts" / POINT_GOAL_TASKS[args.study]
                         if args.study in POINT_GOAL_TASKS else OUTPUT_ROOT / args.study)
    if args.study == "force_steering":
        scale = .25 if args.wind_scale is None else args.wind_scale
        default_directory = default_directory / f"scale_{scale:g}" / "seed_7"
    elif args.wind_scale is not None:
        parser.error("--wind-scale applies to the force_steering study")
    directory = args.directory or default_directory
    if args.study == "force_steering" and args.wind_scale is not None and args.directory is not None:
        observer = output_dir(directory) / "feedback_force/tornado/summary.json"
        if json.loads(observer.read_text(encoding="utf-8"))["wind_scale"] != args.wind_scale:
            parser.error("--wind-scale differs from the recording in --directory")
    if not args.plot_only:
        print(render_comparison(directory, args.study))
    print(plot_ground_paths(directory, args.study))


if __name__ == "__main__":
    main()

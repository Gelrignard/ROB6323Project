"""Score nominal capture-point margins over the inclusive 2–7 s measurement window."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from experiments.wind_sweep.protocol import (
    DEFAULT_DATA, DEFAULT_RESULTS, WINDOW_END_S, WINDOW_START_S,
    load_episodes, method_levels, read_frames, write_csv,
)
from .geometry import signed_margin


RAW_FIELDS = ("com_x_m", "com_y_m", "com_z_m", "com_vx_mps", "com_vy_mps", "loaded_contacts_xy_m")
KEY_FIELDS = ("method", "wind_mps", "episode")
STATS = ("max_margin_m", "mean_margin_m", "p95_margin_m")
FRAME_FIELDS = (*KEY_FIELDS, "time_s", "source", "frame_status", "frame_reason", "xcom_x_m", "xcom_y_m",
                "hull_vertices", "signed_margin_m")
EPISODE_FIELDS = (*KEY_FIELDS, "status", "reason", "metric_status", "metric_reason",
                  "window_frames", "valid_frames", *STATS)
SPEED_FIELDS = ("method", "wind_mps", "status", "episodes", "passed", "failed", "error",
                "scored", "unavailable", *STATS)


def frame_measurement(row):
    if "signed_margin_m" in row:
        value = row["signed_margin_m"]
        if value is None:
            raise ValueError("missing signed_margin_m field; use an empty CSV cell for no contact")
        value = value.strip()
        if not value:
            return {"source": "precomputed", "frame_status": "no_loaded_contact"}
        margin = float(value)
        if not math.isfinite(margin):
            raise ValueError("signed_margin_m must be finite or blank for no loaded contact")
        return {"source": "precomputed", "frame_status": "valid", "signed_margin_m": margin}
    if not all(key in row for key in RAW_FIELDS):
        return {"source": "unavailable", "frame_status": "unavailable"}
    x, y, h, vx, vy = (float(row[key]) for key in RAW_FIELDS[:-1])
    if h <= 0 or not all(math.isfinite(v) for v in (x, y, h, vx, vy)):
        raise ValueError("CoM position and velocity must be finite and CoM height must be positive")
    xcom = np.asarray([x, y]) + np.asarray([vx, vy]) * math.sqrt(h / 9.81)
    contacts = json.loads(row["loaded_contacts_xy_m"])
    if not isinstance(contacts, list):
        raise ValueError("loaded_contacts_xy_m must contain a JSON array")
    points = np.asarray(contacts, dtype=float)
    if contacts and (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()):
        raise ValueError("loaded_contacts_xy_m must contain finite [x,y] points")
    margin, count = signed_margin(points, xcom)
    return {"source": "geometry", "frame_status": "valid" if count else "no_loaded_contact",
            "xcom_x_m": xcom[0], "xcom_y_m": xcom[1], "hull_vertices": count,
            "signed_margin_m": margin if count else None}


def score_episode(episode):
    key = {field: getattr(episode, field) for field in KEY_FIELDS}
    summary = {**key, "status": episode.status, "reason": episode.reason, "metric_status": episode.status,
               "window_frames": 0, "valid_frames": 0}
    frames = []
    if episode.status != "passed":
        return summary, frames
    if not (episode.folder / "frames.csv").is_file():
        summary.update(metric_status="unavailable", metric_reason="missing frames.csv")
        return summary, frames
    try:
        rows = read_frames(episode)
    except (OSError, csv.Error, ValueError, TypeError, OverflowError) as exc:
        summary.update(metric_status="unavailable", metric_reason=str(exc))
        return summary, frames
    margins = []
    invalid_reason = ""
    for row in rows:
        t = float(row["time_s"])
        # Simulator clocks can accumulate sub-nanosecond errors at either endpoint.
        if t < WINDOW_START_S - 1e-9 or t > WINDOW_END_S + 1e-9:
            continue
        try:
            measurement = frame_measurement(row)
        except (TypeError, ValueError, OverflowError) as exc:
            measurement = {"source": "precomputed" if "signed_margin_m" in row else "geometry",
                           "frame_status": "invalid", "frame_reason": str(exc)}
            if not invalid_reason:
                invalid_reason = f"invalid margin input at {t:g} s: {exc}"
        frames.append({**key, "time_s": t, **measurement})
        if measurement["frame_status"] == "valid":
            margins.append(measurement["signed_margin_m"])
    summary.update(window_frames=len(frames), valid_frames=len(margins))
    if invalid_reason:
        summary.update(metric_status="unavailable", metric_reason=invalid_reason)
    elif (len(frames) < 2 or float(rows[0]["time_s"]) > WINDOW_START_S + 1e-9
          or float(rows[-1]["time_s"]) < WINDOW_END_S - 1e-9):
        summary.update(metric_status="unavailable",
                       metric_reason=f"timestamps must span {WINDOW_START_S:g}–{WINDOW_END_S:g} s "
                                     "with at least two frames in the window")
    elif margins:
        summary.update(metric_status="scored", max_margin_m=max(margins), mean_margin_m=np.mean(margins),
                       p95_margin_m=np.percentile(margins, 95, method="linear"))
    else:
        reason = ("margin inputs unavailable" if frames[0]["source"] == "unavailable"
                  else "no loaded contacts in window")
        summary.update(metric_status="unavailable", metric_reason=reason)
    return summary, frames


def speed_summary(method, speed, episodes):
    row = {"method": method, "wind_mps": speed, "episodes": len(episodes)}
    for status in ("passed", "failed", "error"):
        row[status] = sum(ep["status"] == status for ep in episodes)
    scored = [ep for ep in episodes if ep["metric_status"] == "scored"]
    row.update(scored=len(scored), unavailable=row["passed"] - len(scored))
    outcomes = {ep["metric_status"] for ep in episodes}
    row["status"] = next(iter(outcomes)) if len(outcomes) == 1 else ("mixed" if outcomes else "untested")
    if scored:
        # Each scored repeat has the same weight, regardless of its valid frame count.
        row.update({stat: np.mean([ep[stat] for ep in scored]) for stat in STATS})
    return row


def process(data, output):
    episodes, frames, by_speed = [], [], []
    for method, speed, trials in method_levels(load_episodes(data)):
        level = []
        for episode in trials:
            summary, samples = score_episode(episode)
            level.append(summary)
            frames.extend(samples)
        episodes.extend(level)
        by_speed.append(speed_summary(method, speed, level))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "frames.csv", FRAME_FIELDS, frames)
    write_csv(output / "episodes.csv", EPISODE_FIELDS, episodes)
    write_csv(output / "by_speed.csv", SPEED_FIELDS, by_speed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS / "experiment_3_margin")
    args = parser.parse_args(argv)
    process(args.data, args.output)


if __name__ == "__main__":
    main()

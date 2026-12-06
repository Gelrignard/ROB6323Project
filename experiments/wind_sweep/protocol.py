"""Portable inputs for the three crosswind experiments. All coordinates use SI units."""

import csv
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


WIND_SPEEDS = (0, 3, 6, 9, 12, 15, 20, 25, 30, 35)
METHODS = ("dial_mpc", "current_mpc", "ppo", "sac")
DURATION_S = 10.0
WINDOW_START_S = 2.0
WINDOW_END_S = 7.0
_ROOT = Path(__file__).resolve().parents[2] / "outputs" / "experiments" / "crosswind"
DEFAULT_DATA = _ROOT / "recordings"
DEFAULT_RESULTS = _ROOT / "results"


@dataclass(frozen=True)
class Episode:
    folder: Path
    method: str
    wind_mps: float
    episode: str
    status: str
    elapsed_s: float
    reason: str


def _nonnegative(value, field):
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a finite nonnegative number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be a finite nonnegative number")
    return number


def load_episodes(data):
    """Read one episode.json per completed attempt; ignore private staging directories."""
    data = Path(data)
    if not data.is_dir():
        raise FileNotFoundError(f"Recording directory does not exist: {data}")
    episodes = {}
    for path in sorted(data.rglob("episode.json")):
        if any(p.startswith(".") for p in path.relative_to(data).parts):
            continue
        try:
            item = json.loads(path.read_text(encoding="utf-8-sig"))
            method, status = item["method"], item["status"]
            if method not in METHODS or status not in ("passed", "failed", "error"):
                raise ValueError(f"Unknown method {method!r} or status {status!r}")
            number = item["episode"]
            if isinstance(number, bool) or not isinstance(number, (str, int)) or not str(number).strip():
                raise ValueError("episode must be a nonempty identifier")
            wind = _nonnegative(item["wind_mps"], "wind_mps")
            elapsed = _nonnegative(item["elapsed_s"], "elapsed_s")
            if elapsed > DURATION_S + 1e-3 or (status == "passed" and elapsed < DURATION_S - 1e-3):
                raise ValueError("elapsed_s must describe the 10 s trial or its early termination")
            key = method, wind, str(number)
            if key in episodes:
                raise ValueError(f"Duplicate trial {key}, also present in {episodes[key].folder}")
            episodes[key] = Episode(path.parent, *key, status, elapsed, item.get("reason") or "")
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    return [episodes[key] for key in sorted(episodes)]


def method_levels(episodes):
    """Yield every method and wind level, including cells without a recording."""
    by_key = {}
    for ep in episodes:
        by_key.setdefault((ep.method, ep.wind_mps), []).append(ep)
    winds = sorted(set(WIND_SPEEDS).union(wind for _, wind in by_key))
    for method in METHODS:
        for wind in winds:
            yield method, wind, by_key.get((method, wind), [])


@contextmanager
def staged_file(path):
    """Publish a finished table or figure in one rename on the destination filesystem."""
    with TemporaryDirectory(dir=path.parent) as scratch:
        staged = Path(scratch) / path.name
        yield staged
        staged.replace(path)


def write_csv(path, columns, rows):
    with staged_file(path) as staged:
        with staged.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


def read_frames(ep):
    """Read optional telemetry on its native time grid, without importing a simulator."""
    path = ep.folder / "frames.csv"
    if not path.is_file():
        return []
    frames = []
    previous = -math.inf
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "time_s" not in reader.fieldnames:
            raise ValueError(f"{path}: frames.csv requires a time_s header")
        for row in reader:
            try:
                if None in row:
                    raise ValueError("extra CSV fields; quote the contacts JSON as one CSV field")
                time = _nonnegative(row["time_s"], "time_s")
                if time <= previous or time > ep.elapsed_s + 1e-3:
                    raise ValueError("timestamps must increase and stay inside the trial")
                if "x_m" in row and not math.isfinite(float(row["x_m"])):
                    raise ValueError("x_m must be finite")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
            previous = time
            frames.append(row)
    return frames

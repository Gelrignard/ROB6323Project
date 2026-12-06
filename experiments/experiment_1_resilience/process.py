"""Find the highest observed passing wind speed for each controller."""

import argparse
from pathlib import Path

from experiments.wind_sweep.protocol import (
    DEFAULT_DATA, DEFAULT_RESULTS, METHODS, load_episodes, method_levels, write_csv,
)


def process(data, output):
    episodes = load_episodes(data)
    trial_rows = [dict(method=e.method, wind_mps=e.wind_mps, episode=e.episode, status=e.status,
                       elapsed_s=e.elapsed_s, reason=e.reason) for e in episodes]
    levels = []
    for method, wind, runs in method_levels(episodes):
        counts = {s: sum(e.status == s for e in runs) for s in ("passed", "failed", "error")}
        outcomes = [s for s, n in counts.items() if n]
        status = outcomes[0] if len(outcomes) == 1 else "mixed"
        if not runs:
            status = "untested"
        levels.append(dict(method=method, wind_mps=wind, status=status, attempts=len(runs), **counts))

    summaries = []
    for method in METHODS:
        observed = [row for row in levels if row["method"] == method and row["attempts"]]
        passes = [row for row in observed if row["passed"]]
        peak = max((row["wind_mps"] for row in passes), default=None)
        failures_above = [row["wind_mps"] for row in observed
                          if row["failed"] and peak is not None and row["wind_mps"] > peak]
        peak_row = next((row for row in passes if row["wind_mps"] == peak), {})
        summaries.append(dict(method=method, highest_observed_pass_mps=peak,
                              passes_at_highest=peak_row.get("passed"), attempts_at_highest=peak_row.get("attempts"),
                              lowest_tested_failure_above_mps=min(failures_above, default=None),
                              passed=sum(row["passed"] for row in observed), failed=sum(row["failed"] for row in observed),
                              error=sum(row["error"] for row in observed)))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "trials.csv", ("method", "wind_mps", "episode", "status", "elapsed_s", "reason"), trial_rows)
    write_csv(output / "levels.csv", levels[0].keys(), levels)
    write_csv(output / "limits.csv", summaries[0].keys(), summaries)
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Directory containing episode.json files")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS / "experiment_1_resilience")
    args = parser.parse_args(argv)
    for row in process(args.data, args.output):
        peak = row["highest_observed_pass_mps"]
        print(f"{row['method']}: {peak:g} m/s highest observed pass" if peak is not None
              else f"{row['method']}: no observed pass")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()

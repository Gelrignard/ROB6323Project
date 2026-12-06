"""Print the key metrics of a wind training run: python rl/show_progress.py <run_dir> [--keys]"""
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
L = [json.loads(x) for x in open(run / "progress.jsonl")]
if "--keys" in sys.argv:
    print(sorted({k for m in L for k in m}))
cols = ["episode/success", "episode/fall", "episode/timeout", "episode/level", "episode/wind_mean", "episode/td_rate",
        "episode/dist_left", "eval/episode_success", "eval/episode_fall", "eval/episode_td_rate", "eval/episode_dist_left"]
for m in L:
    s = " ".join(f"{c.replace('episode/', '').replace('eval/episode_', 'eval_')}={m[c]:.3g}" for c in cols if c in m)
    print(f"{m['step']:>11,d} {m['wall_s']:6.0f}s {s}")

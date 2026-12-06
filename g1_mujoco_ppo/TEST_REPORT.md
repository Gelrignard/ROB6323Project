# Test report: clean-machine test of this folder

Date: 2026-12-05 (first attempt 2026-12-04). The folder was copied to a fresh temporary
folder on Windows and another in WSL2; brand-new virtual environments were created there
(the author's own environments were not used) and the README was followed step by step.

| | Baseline test | PPO test |
|---|---|---|
| OS | Windows 11 Home | WSL2, Ubuntu 22.04.5 |
| Python | 3.12.8 | 3.10.12 |
| Hardware | 16 logical cores, 32 GB RAM | NVIDIA RTX 3080 |
| Key versions | mujoco 4.0.1 | jax 0.6.2, mujoco / mjx 3.4.0, brax 0.14.1, playground 0.1.0 (git `cc75043`) |

## Result: every README step passes (second attempt)

### Baseline (Windows)

| Step | Result | Time |
|---|---|---|
| `python -m venv .venv` (Python 3.12) | OK | 8 s |
| `git clone https://github.com/unitreerobotics/unitree_rl_gym.git` (commit `276801e`) | OK | 4 s |
| `pip install -r requirements.txt`, `pip check` | OK, no broken requirements | 154 s |
| `python wind_suite.py --only walk --seeds 1 --out runs/suite_test` | OK; stopped after the first cases, as planned | 74 s to the first result |

First finished cases (32 runs on 14 workers):

    [1/32] walk_uniform_a+90_w+0_s0: fell at 12.0 m/s
    [2/32] walk_uniform_a+45_w+0_s0: fell at 13.0 m/s

Published 5-seed means for the same cases: 12.0 and 13.4 m/s.

### PPO (WSL2)

| Step | Result | Time |
|---|---|---|
| `python3 -m venv .venv` | OK | 2 s |
| `pip install -r requirements-rl.txt`, `pip check` | OK, no broken requirements | 130 s |
| `python -c "import jax; print(jax.devices())"` | `[CudaDevice(id=0)]` | 1 s |
| `python rl/verify_drag.py` | OK (downloads MuJoCo Menagerie on first use). Force: JAX = CPU model to 0.00%; moment within 2.5%; ground reaction within 0.5% | 128 s |
| `python rl/play.py checkpoints/ppo_v7_090M --level 15 --out out/play15` | OK: 8 episodes at 15 m/s: 3 reached the goal, 4 still walking at 40 s, 1 fell; video written (1.8 MB) | 243 s |
| `python rl/contract_eval.py checkpoints/ppo_v7_090M --out out/contract --seeds 1` | OK: `summary.csv`, `results.csv`, fall logs, 4 videos | 1200 s |
| `JAX_PLATFORMS=cpu python rl/play.py checkpoints/ppo_v7_090M --level 15 --episodes 2 --seconds 10 --out out/play15_cpu` | OK on CPU: both episodes walking, video written | 77 s |
| `python rl/train_wind.py --name smoke --timesteps 2000000 --envs 512 --evals 2` | Starts on the GPU, compiles, prints its first evaluation line (step 0) after 287 s; stopped 20 s later as planned. Run folder with `config.json`, `progress.jsonl`, `tb/` created. No checkpoint yet at that point. | about 5 min |

Note on the training smoke run: the task asked for a 2-minute run, but JAX compilation alone
takes almost 5 minutes, so it was left running until the first progress line and then stopped.
It shows that training starts; it does not test a full training run.

### Contract numbers: this test (1 seed) against the published ones (5 seeds)

Fall speed, m/s at 1 m height. Wind from: head / left / tail / right.

| Case | This test, 1 seed | Published, mean of 5 seeds |
|---|---|---|
| Walk, steady | 22.0 / 22.5 / 22.0 / 22.0 | 21.9 / 22.7 / 22.4 / 22.6 |
| Walk, gusts | 17.5 / 19.0 / 16.5 / 18.0 | 17.1 / 17.4 / 16.8 / 16.7 |
| Stand, steady | 21.5 / 18.0 / 21.5 / 14.0 | 22.7 / 20.6 / 20.8 / 21.6 |
| Stand, gusts | 17.0 / 18.5 / 17.0 / 15.5 | 16.9 / 10.0 / 16.8 / 16.7 |

- **Walking matches**: about 22 m/s steady and 17-19 m/s in gusts, within 0.6 m/s (steady) of
  the published means. Gusts from the left and right came out 1.3-1.6 m/s higher in this single seed.
- **Standing varies much more between seeds**, as already reported (slow posture drift;
  published SD up to 6.8 m/s for gusts from the left). Single-seed values differ from the
  published means by up to 7.6 m/s (steady from the right: 14.0 against 21.6). Use
  `--seeds 5` to compare standing numbers.

## Problems found and fixed

1. **No ffmpeg on a clean Linux** (attempt 1): `rl/play.py` ran its 8 episodes, then crashed
   writing the video (`Program 'ffmpeg' is not found`). The author's environment had an ffmpeg
   link added by hand. Fix: `imageio-ffmpeg` added to `requirements-rl.txt`, and new
   `rl/ffmpeg_setup.py` (imported by the six scripts that write videos) points mediapy at that
   binary when no `ffmpeg` is on PATH. Attempt 2 passed.
2. **MuJoCo Playground version**: `requirements-rl.txt` said `playground<1.0`; the environment
   actually used Playground installed from git at commit `cc75043` (version 0.1.0). Now pinned
   to that commit. Also pinned jax 0.6.2, mujoco / mjx 3.4.0, brax 0.14.1, flax, orbax, and added
   the missing `tensorboardX` (needed by `train_wind.py`).
3. **Baseline suite out of memory** (attempt 1): all cases failed with `MemoryError` /
   "STL file is empty" because the WSL test was running at the same time (about 6 GB of RAM free
   for 14 workers). Rerun alone it passed. README now mentions `--workers 4` for low memory.
4. **First WSL attempt cut off**: WSL was shut down overnight during the contract evaluation;
   the whole WSL test was rerun from a fresh copy and a fresh environment.
5. **README headline table**: three baseline numbers were wrong (headwind gusts 12.0 -> 12.2;
   from the right 17.7 / 14.2 -> 18.1 / 13.9), corrected from
   `results/baseline_suite_v4/tables/baseline.csv`.
6. **`rl/r3_charts.py`** default `--ppo-summary` pointed at a folder that is not in this repo;
   now `results/contract_eval_v7_090M/summary.csv`.

## Not tested

- `circle_unitree.py` (opens a viewer window), the full 1.5 h baseline suite,
  `wind_suite_analysis.py`, the 5-seed contract evaluation, `rl/sac_style_eval.py`, and a full
  training run. They are listed in the README under "Other commands (not re-run in the clean test)".
- macOS and native Linux for the baseline; Python versions other than 3.12 (baseline) and 3.10 (PPO).
- `report/` scripts and `rl/r3_*.py`, `report/make_*.py`: they need raw run data that is not included.
- `my_run_scripts/`: record only, not meant to run elsewhere.
- `report/G1_wind_gait_report.pdf` still names the author's project folder in its text
  (Section 6); the PDF was not rebuilt because that needs the raw data.

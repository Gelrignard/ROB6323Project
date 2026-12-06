# Unitree G1 in wind: MuJoCo baseline and PPO

My part of the ROB-GY 6323 wind-resistant humanoid project (team repo:
https://github.com/Gelrignard/ROB6323Project).

**Tested on:** Windows 11 (baseline) and WSL2 Ubuntu 22.04 with an RTX 3080 (PPO), 2026-12-05.
Every command in sections 1 and 2 was run on a clean copy of this folder with brand-new virtual
environments; results are in `TEST_REPORT.md`.

## Headline results (wind speed at 1 m height, mean fall speed over 5 seeds)

| Walking | Baseline, steady | PPO, steady | Baseline, gusts | PPO, gusts |
|---|---|---|---|---|
| Headwind | 14.6 | 21.9 | 12.2 | 17.1 |
| From the left | 12.0 | 22.7 | 9.6 | 17.4 |
| From the right | 18.1 | 22.6 | 13.9 | 16.7 |
| Tailwind | 19.0 | 22.4 | 15.3 | 16.8 |

Baseline = Unitree's pretrained walking policy, never trained in wind (MuJoCo CPU).
PPO = policy v7, 90M steps, MuJoCo Playground / MJX, no helper controllers.
Both use the same shielded, calibrated per-part drag model.

Known limits: the PPO policy walks well only at its trained speed (0.6 m/s), and
when standing for minutes in gusts its stance slowly widens until it tips.

## 1. Baseline (Windows, macOS or Linux; CPU only; Python 3.12)

Run everything from this folder (the scripts find each other by relative path).

    python -m venv .venv
    .venv\Scripts\activate                 # Windows  (Linux/macOS: source .venv/bin/activate)
    git clone https://github.com/unitreerobotics/unitree_rl_gym.git
    pip install -r requirements.txt

`unitree_rl_gym` must sit inside this folder: it provides the G1 model and the pretrained policy
`motion.pt` (tested with commit `276801e`).

Short headless test (the walking part of the suite, 1 seed = 32 runs in parallel):

    python wind_suite.py --only walk --seeds 1 --out runs/suite_test

Each line `[i/32] walk_... : fell at X m/s` is one finished case. It uses all CPU cores but 2 and
about 1 GB of RAM per worker; on a machine with little free memory add `--workers 4`.

## 2. Trained policy and training (Linux or WSL2; Python 3.10; NVIDIA GPU for training)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-rl.txt
    python -c "import jax; print(jax.devices())"     # should list a CUDA device

The first run downloads the G1 model (MuJoCo Menagerie) through MuJoCo Playground; this needs `git`.

**Check the drag model** (JAX port against the CPU reference; writes `rl/drag_verification.*`):

    python rl/verify_drag.py

**Watch the trained policy** (checkpoint in `checkpoints/ppo_v7_090M/`): 8 episodes walking to a
goal in 15 m/s wind, prints one line per episode and writes a video:

    python rl/play.py checkpoints/ppo_v7_090M --level 15 --out out/play15

Without a GPU (slower; fewer, shorter episodes):

    JAX_PLATFORMS=cpu python rl/play.py checkpoints/ppo_v7_090M --level 15 --episodes 2 --seconds 10 --out out/play15_cpu

**Shared test (benchmark contract)**, 1 seed = 16 runs (walk and stand, 4 wind directions,
steady and gusts); the published numbers use `--seeds 5`:

    python rl/contract_eval.py checkpoints/ppo_v7_090M --out out/contract --seeds 1

Results: `out/contract/summary.csv` (fall speed per case).

**Train** (smoke test: small and short, just to see it run; stop it with Ctrl+C):

    python rl/train_wind.py --name smoke --timesteps 2000000 --envs 512 --evals 2

Compiling takes about 5 minutes before the first progress line appears. Each run goes to `runs_rl/wind/<date>-<name>/` (checkpoints, `progress.jsonl`, TensorBoard).
To continue training from the shipped policy add `--restore checkpoints/ppo_v7_090M`.

How v7 was made: actor warm-started (`--warm-js`) from a Playground G1 joystick policy we trained
first, then stages v4 -> v7 with the curriculum and randomisation changes in
`results/round3/earlier/STATUS.md`; v7 itself was `--timesteps 90000000 --evals 6 --lr 1e-4
--dr requested --restore <v6 checkpoint>` (see `my_run_scripts/run_v7.sh`). The intermediate
checkpoints are not included, so the shipped checkpoint is the starting point.

## Folders

| Path | Contents |
|---|---|
| `wind.py`, `wind_field.py`, `shield.py`, `runs/shield/` | Wind and drag model, shielding tables |
| `circle_unitree.py`, `wind_suite.py`, `wind_suite_analysis.py` | Baseline robot and experiment suite |
| `wind_circle_experiment.py`, `gait_analysis.py`, `compare_turn_direction.py` | Earlier circle study |
| `rl/` | PPO in wind: environment (`g1_wind_goal.py`), training, the JAX drag port (`wind_mjx.py`), evaluation |
| `checkpoints/ppo_v7_090M/` | The trained policy (brax/orbax checkpoint; `training_config.json` = its settings) |
| `results/baseline_suite_v4/` | Baseline tables |
| `results/contract_eval_v7_090M/` | PPO v7 on the shared test: tables and videos |
| `results/round3/` | Drag cross-check, contract, SAC-style test, failure analysis, charts, videos |
| `report/` | Baseline report PDF and the scripts that built it (they need raw run data, not included) |
| `my_run_scripts/` | My own launch scripts, kept as a record; they contain paths from my PC and do not run elsewhere |
| `requirements*.txt` | Install lists; `*-lock.txt` = exact `pip freeze` of the environments used |

## Other commands (used for the results, not re-run in the clean test)

    python circle_unitree.py --wind --arms down          # opens the MuJoCo viewer: stock robot in a rising side wind
    python wind_suite.py --workers 8 --out runs/suite_new              # full baseline suite, about 1.5 h
    python wind_suite_analysis.py --suite runs/suite_new --compare ""  # tables and plots
    python rl/contract_eval.py checkpoints/ppo_v7_090M --out out/contract5 --seeds 5   # published contract numbers
    python rl/sac_style_eval.py checkpoints/ppo_v7_090M --out out/sac_style            # fixed-speed test

## Conventions

- Wind speed is quoted at 1 m height.
- Wind direction is where the wind comes from, relative to the robot: 0 = headwind, +90 = from the left.

## Not included

Training runs, older checkpoints and raw experiment logs (about 50 GB), and the
`unitree_rl_gym` repository (clone it as shown above). See `LICENSE.md` for third-party projects.

## Tested on

| | Baseline | PPO |
|---|---|---|
| OS | Windows 11 Home | WSL2, Ubuntu 22.04.5 |
| Python | 3.12.8 | 3.10.12 |
| GPU | not used | NVIDIA RTX 3080 |
| Date | 2026-12-05 | 2026-12-05 |

Details and numbers: `TEST_REPORT.md`.

# STATUS: benchmark-contract branch (unattended run, 2026-12-03)

Running log of the benchmark-contract work. Newest entries at the bottom of each task. Branch is local only
(not pushed). Teammates' defaults are unchanged; new things are added as new files or new options.

## Plan / order
- Task 4 (PPO, GPU) started first in the background; Tasks 1, 2, 3, 5 on the CPU meanwhile; Task 6 at the end.

## Log

### 13:50 Setup
- Cloned https://github.com/Gelrignard/ROB6323Project to WSL (team repo clone), branch `benchmark-contract`
  (from `cad0799`).
- Repo pins Python 3.12 / mujoco 3.17.0. CPU tasks run with a separate Windows venv outside the repo
  (a separate Windows venv), so the WSL memory stays free for GPU training.

### 13:49 Task 4: PPO fixes and training started (WSL, GPU)
Code: `rl/g1_wind_goal.py` (synced to `<project>/rl`); v4 version kept as
`rl/g1_wind_goal_v4.py`.
- **Why the curriculum never left 0-5 m/s:**
  1. Promotion needed goal success > 80% (EMA over windy episodes); v4 reached only about 16-20% of goals.
  2. Each environment ran only about one 60 s episode per 9 min of wall time (4,096 envs at about 23k steps/s),
     and the EMA rate was 0.1 starting from 0. Even with perfect episodes it would have needed about 15 episodes
     (more than 2 h) per level.
- **Fixes (v5):**
  - The curriculum promotes on survival (no fall), EMA 0.3 starting at 0.5; episodes shortened to 40 s.
  - Standing shuffle: 15% "stand" episodes (goal = start, zero command). When the XCoM margin is >= 0 the
    gait-phase and air-time rewards are off and a stand-still reward (both feet down, low foot speed) is on.
    When XCoM < 0 (pushed) the gait rewards come back, so stepping is allowed.
  - Near the goal (< 1 m) no minimum forward command, so the robot turns in place instead of circling.
  - New metrics: clean touchdowns/s (contacts >= 60 ms), chatter share, stand success, goal success. A small
    penalty on < 60 ms contacts.
- **Run:** `<project>/runs_rl/wind/20261203-134926-stage2_v5_curriculum`. Full warm start (actor + critic)
  from `stage1_v4_warm/checkpoints/000020070400`, lr 1e-4, 250M steps (about 3-3.5 h), evaluation at 15 m/s
  every about 20M steps.
- 14:03: running (7.9M steps). Step-0 evaluation (= v4) at 15 m/s: 15 s survival, 83% falls, 7% goals, 3.7 clean
  touchdowns/s, 39% of contacts shorter than 60 ms (chatter).

### 13:55 Task 1 done: `docs/benchmark_contract.md`
- Wind at 1 m: log profile ×0.60 of u(10 m); SAC power law ×0.72 of U10. Heading = wind-from (0 head, +90 left);
  SAC airflow heading → contract = (sac + 180) mod 360.
- Protocol from the baseline: 0.5 m/s steps, 1 s ramp, 8 s / 20 s holds, 4 directions, steady and Dryden, 5 seeds,
  fall = pelvis < 0.45 m or tilt > 60°. Report fall speed, F/mg and overturning moment.
- One unassisted run per controller. The old baseline walking cases were assisted (heading controller).
- **Conflicts with experiments/README.md:**
  - vortex field vs uniform wind;
  - field-peak speed vs speed at the robot;
  - a 16 m × 10 m arena vs a long walk;
  - goal-disk pass vs fall speed;
  - 3 vs 5 seeds.
  - Upright criteria and step sizes agree; the old baseline used pelvis < 0.5 m.

### 13:58 Task 3 (part 1): shielded drag option in sim_env
- sim_env's G1 is the MuJoCo Menagerie G1: same bodies/joints as the baseline robot, and its `stand` keyframe has
  the baseline's arms-down pose. The existing shielding table applies; no rebuild was needed.
- New `sim_env/shielded_drag.py` (numpy port of the verified JAX/C ellipsoid model, shielding, calibration;
  same interface as SurfaceDrag). New option `G1PhysicsEnv(drag_model="shielded")` and `--drag-model shielded`;
  the default (`lumped`) is unchanged.
- `sim_env/tests/test_shielded_drag.py`: all steady-wind reference cases of the CPU baseline model
  (4 poses × 6 headings × 3-35 m/s) agree within 5% in force and in overturning moment. The default env is
  checked as unchanged. 2 passed.
- How the repo's code runs here: `~/repo_venv` (Python 3.12, mujoco 3.17, created with uv, outside the repo).
  Windows Python on the `\\wsl.localhost` path failed: MuJoCo cannot open the mesh files through that path.

### 14:00 Task 2 done: `docs/drag_crosscheck.md`, `experiments/drag_crosscheck/`
Standing G1 at 20 m/s; Cd on the silhouette:

| Model | Cd range (mean) | Statue tip speed head / side / tail |
|---|---|---|
| shielded | 1.05-1.32 (1.17) | 11.3 / 25.3 / 16.8 m/s |
| surface (DIAL-MPC) | 1.16-2.51 (1.70) | 8.6 / 19.0 / 12.6 m/s |
| lumped (sim_env default) | 0.84-1.80 | |
| sac_torso | 1.45-3.09 | |
| sac_wake | 0.55-1.29 (0.79) | |
| textbook for this robot | 1.0-1.3 | 11.1-12.6 / 25.5-29.0 / 16.4-18.7 m/s |

- Speed conversion to the shielded model, by tipping moment: surface ×1.22 (1.1 diagonal, 1.3 otherwise);
  sac_wake ×0.81 (0.75 head and diagonal, 1.0 side); sac_torso ×1.57.
- Head-on tip speed on the Menagerie G1 is lower than on the baseline robot (11.3 vs 14.6 m/s) because the heel
  is only 5.3 cm behind the CoM: a geometry difference, not a drag difference.

### 14:05 Task 5 done: `experiments/failure_analysis/`
- `log_format.py`: one `.npz` per episode with t, CoM (+velocity), sole positions and normal forces, joint torques
  + limits, wind at 1 m, mass; optional leg_contact, pelvis height/tilt, requested torques, metadata.
- `analyze.py`:
  - **Fall time:** pelvis < 0.45 m or tilt > 60°.
  - **Onset:** the start of the final CoM descent. The XCoM margin alone does not work: in strong wind the
    robot walks for seconds with its XCoM 0.3-0.5 m outside its feet. My XCoM margin matches the baseline's
    own logged margin within about 5 cm.
  - **Causes** in [onset − 1 s, onset + 0.2 s], in order: tripping (leg contact), torque_saturation
    (≥ 98% of the limit for ≥ 10% of the last second), foot_sliding (loaded sole > 0.3 m/s for ≥ 0.2 s),
    feet_crossing (soles < 9 cm apart when no contact signal), tipping. All flags are kept.
- `adapters.py`: converts the baseline suite's 500 Hz logs.
- **Baseline example (40 walking runs, suite_v4):**

| Wind | Classification |
|---|---|
| From the left | feet crossing in 10/10 (agrees with the baseline's leg-contact study) |
| Tail and right | ankle-pitch torque saturation (50 N m) in 19/20; new finding, the earlier analysis checked only hip roll |
| Head | mixed: 6 crossing, 2 tipping, 2 saturation |

- Problem found and fixed: the first version used the XCoM-negative stretch as the onset, which put the onset at
  the window edge for almost every run; the foot-distance proxy labelled head- and tailwind falls as trips.
### 14:08 Task 3 (part 2): DIAL-MPC with the shielded drag (running, background)
- New option `python -m mpc ... --drag-model {surface,shielded}` (default `surface`, unchanged); `run_case` reads
  `args.drag_model` if present.
- Smoke test passed (0.2 s): 0.44 s of wall time per 20 ms control step, so a 65 s trial takes about 25 min.
- Running: max-wind task (10 m goal, 0.10 m disk, 65 s), seed 7, vortex scales 0.5 / 0.75 / 1.0
  (field peaks 6 / 9 / 12 m/s), `--drag-model shielded`. Output `outputs/experiments/dial_mpc_shielded/seed7/`.
- I also started the same three scales with `surface` for a head-to-head comparison, then stopped them after about
  2 min: 6 processes × 8 rollout threads slowed the PPO training by about 20%. Partial (incomplete) surface folders
  are left in the same output folder and should be ignored.
### 14:25 Task 3 (part 2) result: DIAL-MPC with shielded drag, seed 7

| Vortex scale | Peak / mean wind at the robot (1 m) | Peak drag | Result |
|---|---|---|---|
| 0.5 | 5.4 / 4.7 m/s | 4.1 N | **pass**: goal at 52.2 s, upright to 65 s |
| 0.75 | 8.2 / 7.1 m/s | 8.9 N | **pass**: goal at 52.3 s |
| 1.0 | 10.9 / 10.8 m/s | 15.6 N | **fail**: pelvis/tilt limit at 4.2 s |

DIAL-MPC (unassisted planner, goal fixed) tolerates about 8 m/s at the robot and fails at about 11 m/s with the
shielded drag. New helper `experiments/dial_mpc/shielded_peaks.py` reports the speed at the robot.

### 14:55 Task 4: v5 stopped at 43M steps; v6 started
- **v5 at 41.8M:**
  - Evaluation at 15 m/s: 16 s survival, 70% falls, 18% goals reached.
  - Training: fall rate 0.83 → 0.60, goal success 0.26.
  - Curriculum: first promotions (mean level 5.3). Too slow to reach 15-20 m/s in the budget.
  - Gait: clean touchdowns 3.7 → 4.1/s and chatter about 31%. Starting to drift above the normal 2.5-3.
- **Diagnosis** (`rl/dr_check.py`: exact training wrapper, sampled actions, 64 envs, 40 s, level 5):

| Randomization | Envs with at least one fall |
|---|---|
| Playground's G1 randomization (used up to v5) | 70% |
| None | 31% |
| Only the plan's list (friction 0.4-1.0, masses ±10%, motor strength ±15%) | 34% |

  - Friction itself is not the cause; Playground's extra joint friction-loss (×0.5-2), armature and
    default-pose jitter are. They were not in the plan.
  - The training fall metric is episode-weighted: envs that fall repeatedly log many short episodes. So the logged
    fall rate and the logged mean level are pessimistic.
- **v6:** `<project>/runs_rl/wind/20261203-145635-stage2_v6_dr`. Continued from v5's 41.8M checkpoint,
  `--dr requested` (new option; the default is unchanged), 150M steps (about 2.2 h), lr 1e-4, evaluations every
  about 19M steps. The curriculum restarts at 5 m/s, but promotes after about 2 surviving episodes.
### 15:33 Task 4: v6 stopped at about 20M steps; v7 started
- **v6 at 18.8M** (plan-only randomization):

| Metric | v5 | v6 |
|---|---|---|
| Training fall rate (episode-weighted) | 0.6-0.8 | about 0.4 |
| Goal success | 0.26 | about 0.4 |
| Clean touchdowns/s | 3.7-4.1 | 3.2-3.4 |
| Chatter | 31% | 27% |
| Evaluation at 15 m/s | | 20 s survival, 57% falls, 24% goals |

  - The curriculum was still at 5 m/s.
- **Root cause of the stuck curriculum** (the remaining one): with 4,096 envs each env gets only about 4,600 steps
  per 19M, so 2-3 episodes. One curriculum trial per episode gives each env about 18 trials in the whole run.
- **v7 fix:** one curriculum trial per 10 s of windy walking (survived = 1, fall = 0), EMA 0.3, promote at > 0.8.
  About 70 trials per env. The level rises within an episode, like the contract's rising-wind protocol.
- **v7:** `<project>/runs_rl/wind/20261203-153246-stage2_v7_segcurr`, from v6's 18.8M checkpoint, 90M steps
  (about 1.6 h), evaluation every 15M steps.
### 16:15 Task 4: contract evaluation harness (`Humanoidinwind/rl/contract_eval.py`) and a policy finding
- **Harness:** unassisted constant command (straight walk, or zero), uniform wind rising 0.5 m/s per level
  (1 s ramp, holds 8 s / 20 s), 4 directions × steady/gusts × 5 seeds, contract fall criterion (the training-only
  XCoM and self-contact terminations are disabled). It writes results/summary CSVs, failure-analysis logs (with the
  real leg-contact sensors) and videos.
- **Finding:** the fine-tuned policy only walks stably at its training command. In calm air, 3 s, 4 starts each:

| Constant command | Starts that fell |
|---|---|
| vx = 0.6 m/s (the goal command when the goal is ahead) | 0/4 |
| zero (stand) | 0/4 |
| vx = 0.5 | 3/4 |
| vx = 0.3 | 3/4 |
| vx = 0.5 with yaw ±0.1 rad/s | 3/4 |

  The goal-derived command is almost always exactly 0.6 m/s straight, so the policy overfit to it. Next step:
  randomise the command speed in training.
- The contract evaluation therefore uses **0.6 m/s** (still constant and unassisted), not the contract's 0.5 m/s.
### 16:20 Task 4: v7 progress (47M of 90M steps)
- **Curriculum works now:** level 5 → 8.6 (18M) → about 14.8 m/s (47M, episode-weighted); gusts in about 35-40%
  of windy episodes.
- **Evaluation at 15 m/s:**

| Steps | Survival | Falls |
|---|---|---|
| 0 | 19.7 s | 57% |
| 18M | 21.7 s | 54% |
| 36M | 23.9 s | 50% |

- **Gait stable:** clean touchdowns 3.4-3.7/s, chatter about 25%.
### 17:15 Task 4 done: v7 trained to 90M; contract evaluation of the best checkpoint
- **v7 final (90.1M; the best checkpoint on every measure):**

| Measure | v7 start | 90.1M |
|---|---|---|
| Evaluation at 15 m/s: falls | 57% | 34% |
| Survival | 19.7 s | 29 s |
| Goals reached | 27% | 32% |
| Clean touchdowns/s | 3.7 | 3.3 |
| Chatter | 30% | 23% |

  - Training curriculum level about 22 m/s; gusts in about 40% of windy episodes.
  - Checkpoint: `<project>/runs_rl/wind/20261203-153246-stage2_v7_segcurr/checkpoints/000090112000`.
- **Contract evaluation:** `<project>/runs_rl/contract_eval/v7_090M_20261203-164514`. Copies of the CSVs
  and videos are in `results/contract_eval_v7_090M/`.
  - Setup: MJX, nominal model, shielded drag (JAX port), uniform wind, unassisted constant command, 5 seeds;
    80 runs, all ended in a fall.
  - Fall speed at 1 m (mean ± SD over 5 seeds):

| Wind from | Walk 0.6 m/s, steady | Walk, Dryden gusts | Stand (zero command), steady | Stand, gusts |
|---|---|---|---|---|
| head (0) | 21.9 ± 0.8 | 17.1 ± 0.2 | 22.7 ± 0.7 | 16.9 ± 0.8 |
| left (+90) | 22.7 ± 0.7 | 17.4 ± 0.8 | 20.6 ± 1.8 | 10.0 ± 6.8 (early falls) |
| tail (180) | 22.4 ± 0.4 | 16.8 ± 0.4 | 20.8 ± 1.4 | 16.8 ± 1.0 |
| right (-90) | 22.6 ± 1.0 | 16.7 ± 0.8 | 21.6 ± 0.9 | 16.7 ± 1.2 |

  - F/mg at the last survived level: 0.24-0.26 walking steady, 0.15-0.17 with gusts.
  - Overturning moment: 47-52 N m steady, 30-33 N m with gusts.
  - Touchdowns: 3.6/s walking. Stand episodes: 0.4-0.6 touchdowns/s, so the robot now really stands
    (the standing-shuffle fix works).
- **Against the no-training baseline** (MuJoCo, assisted heading control, walking 0.5 m/s): steady 12.0 (left)
  to 19.0 (tail), gusts 9.6-15.3. PPO v7 is +3.4 to +10.7 m/s steady and +1.5 to +7.8 m/s with gusts, and is
  direction-independent: the left-side weakness is gone.
- **Caveats on that comparison:**
  - PPO runs on Playground's G1 in MJX (arms held by PD, waist roll/pitch actuated), not the baseline's
    unitree_rl_gym model.
  - Commanded speed 0.6 vs 0.5 m/s.
  - The heading is relative to the start (unassisted, so the robot may turn).
  - It has not yet been run in the CPU suite.
- **Failure analysis of the 80 PPO falls (real leg-contact sensors):** 63 tipping, 10 tripping (6 with wind from
  the right), 7 foot sliding, 0 torque saturation.

### 17:15 Task 5 addition
- The analyzer now uses the foot-distance crossing proxy only when no leg-contact signal is logged. The baseline
  results are unchanged (no contact signal there).

## SUMMARY (end of day)

| Controller | Robot / simulator | Drag model | Reference height | Best fall speed at 1 m | Assisted? |
|---|---|---|---|---|---|
| Unitree pretrained, no training (MuJoCo baseline) | unitree_rl_gym G1, MuJoCo CPU | shielded | 1 m | walk steady 12.0-19.0, gusts 9.6-15.3; step in place steady 15.2-18.6 | walk: yes (heading controller); step in place: no |
| **PPO v7** (this branch's training) | Playground G1, MJX | shielded (JAX port, verified within 1.4%) | 1 m | **walk steady 21.9-22.7, gusts 16.7-17.4**; stand steady 20.6-22.7, gusts 10.0-16.9 | no (constant 0.6 m/s or zero) |
| DIAL-MPC (seed 7 only) | sim_env G1 (Menagerie), MuJoCo CPU | shielded (new option) | local speed at the robot | passes at 8.2 m/s peak (7.1 mean), falls at 10.9 m/s | fixed goal, no helpers; vortex field |
| DIAL-MPC, earlier team runs | sim_env G1 | surface (×1.1-1.3 too strong) | field peak | not rerun here | |
| SAC (old residual, torso drag) | Isaac | torso CdA 0.43 (too strong, ×1.6) | 10 m | not runnable here | |
| SAC (new, wake drag) | Isaac (not in repo) | wake (×0.75 head-on, ×1.0 side) | 10 m (power law) | not available here | |

**Done:**
- Task 1: contract.
- Task 2: drag cross-check and conversion factors.
- Task 3: shielded drag in sim_env (+ test, + mpc option) and 3 DIAL-MPC trials.
- Task 4: PPO standing, curriculum and randomization fixes; v7 trained; contract evaluation with videos.
- Task 5: failure-analysis tool with baseline and PPO examples.
- Task 6: this summary and TEAM_SUMMARY.md.

**Problems / what did not work:**
- The first curriculum fix (survival per episode) still did not move: too few episodes per env. Fixed in v7
  with 10 s trials.
- Playground's extra randomization doubled the falls; replaced by the plan's list in v6.
- The PPO policy only walks stably at its training command (0.6 m/s); 0.5 m/s straight falls within 3 s in
  calm air.
- The surface-drag DIAL-MPC comparison runs were stopped (CPU contention with training).
- Windows Python cannot run the repo through `\\wsl.localhost` (mesh paths); a separate `~/repo_venv` is used.

**Next steps:**
1. Randomise the PPO command (speed 0.3-0.8, small yaw) so it walks at the contract's 0.5 m/s.
2. Add the 50-step-history actor (distil v7).
3. Evaluate PPO in the CPU suite with a matching robot.
4. DIAL-MPC: 5 seeds, rising uniform wind, shielded drag.
5. SAC: run with shielded drag or report the wake-model centre-of-pressure height.

**Added to the repo for PPO:** `g1_mujoco_ppo/g1_wind/g1_wind_goal_v7.py`, `train_wind_v7.py`,
`contract_eval.py`, `dr_check.py`. These are new files; the existing PPO files are unchanged.
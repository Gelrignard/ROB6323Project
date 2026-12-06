# STATUS: round 3 (2026-12-04, unattended)

All deliverables go to `C:\Users\Owner\Humanoidinwind\round3_results\`. No runs or checkpoints are overwritten
(new folders only); nothing is pushed.

## Task 1: collect earlier results (done)
- `round3_results/earlier/`:
  - `STATUS.md`, `TEAM_SUMMARY.md`, `benchmark_contract.md`, `drag_crosscheck.md`;
  - `drag_crosscheck/` (results.csv/json, factors.json);
  - `dial_mpc_shielded/` (summaries and logs);
  - `failure_analysis/` (baseline_falls.csv, ppo_v7_falls.csv, README).
- **Finished:** the drag cross-check, the contract and the failure analysis.
- **Not finished:** the DIAL-MPC *surface* comparison runs (scales 0.5/0.75/1.0, seed 7). They were stopped after
  about 2 min on 2026-12-03 because of CPU contention with PPO training, so only their partial logs exist. The
  *shielded* DIAL-MPC runs are complete (pass 0.5 and 0.75, fail 1.0).

## Task 2: pick PPO-final (done)
- No `stage2_v8` run exists; nothing is training.
- **PPO-final = v7, `runs_rl/wind/20261203-153246-stage2_v7_segcurr/checkpoints/000090112000`.**
- Gait check (`runs_rl_videos/gait_inspect_v7_090M`, constant 0.6 m/s command, deterministic):

| Wind | Clean touchdowns/s | Contacts < 60 ms | Stance / swing |
|---|---|---|---|
| Calm | 3.2 | 8.5% | 0.38 / 0.18 s |
| 10 m/s headwind | 2.8 | 9.5% | |
| 15 m/s headwind | 2.8 | 17.8% | |
| 15 m/s from the left | 3.3 | 2.9% | |

  - Alternating gait, no flight phase. The short contacts are brief re-touches at heel strike, not vibration.
    It is a normal gait.

## Task 4 (part 1): why PPO-final falls when standing in gusts from the left
- Contract evaluation case stand / gusts / from +90: fall speeds 17.5, 17.0, **5.0, 7.5, 3.0** m/s (mean 10.0 ± 6.8).
  The other three standing-in-gusts directions are 16.7-16.9 m/s.
- The failure-analysis tool labels all five "tipping" (four) or "foot sliding" (one), with no leg contact.
- The two high-wind falls (onset at 20-25 m/s) look like every other direction.
- The three low-wind falls (seeds 2, 3, 4) happened after standing 114-316 s, with the wind at onset only 2.6-7.6
  m/s. The 10 s logs before them show a degenerate posture that had built up over minutes:
  - feet 0.63-0.76 m apart (normal standing is about 0.3 m);
  - torso tilt 25-29°;
  - the robot slowly yawing (up to 100° in 8 s), so the "left" wind came from 117-262° in the robot frame.
  From that splayed stance a small push starts a step it cannot complete, and it tips.
- **Cause:** slow posture drift (stance widening and lean) during long standing, not wind strength.
  - Training episodes are only 40 s, so the policy never stood long enough to see the drift.
  - The tool's 1 s window labels it as tipping; the cause is visible only over minutes.
- **The one fix tried** (per the plan): fine-tune with extra standing episodes in left gusts, at a low learning
  rate:
  - `--stand-prob 0.4 --stand-left-gusts`: wind +90 ± 35°, gusts on, never calm;
  - `--start-level 12.5`;
  - lr 3e-5, `--dr requested`, from PPO-final.
  - Risk: 40 s episodes may still be too short to expose minute-long drift.
## Task 3: SAC-style fixed-speed test on PPO-final (done)
**Script:** `Humanoidinwind/rl/sac_style_eval.py`. **Results:** `round3_results/sac_style/` (runs.csv, table_walk.csv,
table_stand.csv, summary.md).

**Setup:**
- MJX, shielded drag, uniform wind at full strength from t = 0, 20 s episodes.
- 4 directions × {steady, Dryden gusts} × 4 replicas × 5 seeds = 160 runs per speed.
- Walk: the policy's normal goal input, with the goal 100 m straight ahead (it walks at its own 0.6 m/s). No
  helpers.
- Gusts are Dryden (σ = 0.196 × mean); the SAC runs used OU/sinusoidal gusts at 15%.

| Speed at 1 m | U10 ref (u / 0.72) | Walk strict /160 | Walk survived /160 | Survived by direction (head / left / tail / right, of 40) | Stand pass (drift ≤ 0.5 m) | Stand survived |
|---|---|---|---|---|---|---|
| 0 | 0 | 91 | 160 | 40 / 40 / 40 / 40 | 160 | 160 |
| 7 | 9.7 | 49 | 160 | 40 / 40 / 40 / 40 | 121 | 160 |
| 14 | 19.4 | 0 | 157 | 37 / 40 / 40 / 40 | 17 | 156 |
| 20 | 27.8 | 0 | 82 | 10 / 26 / 24 / 22 | | |
| 23 | 31.9 | 0 | 28 | 9 / 11 / 4 / 4 | | |
| 25, 26, 28, 30 | 34.7-41.7 | 0 | 0 | 0 | | |

- **Strict failures** (survived runs): mainly the final lateral error > 0.5 m. Even in calm air the robot ends a
  median 0.47 m to the side after about 11.7 m, because with a goal 100 m away a 0.5 m offset is only 0.3° of
  bearing. From 14 m/s, distance (> 12 m or < 8 m) and velocity RMSE > 0.25 also fail. Heading error and pelvis
  height almost always pass.
- **Variant B** (goal 10 m ahead, to match the 8-12 m strict window): **0/160 survived even in calm air.** Near
  the goal the policy's command drops below 0.6 m/s and turns, which it cannot do (the command-overfit
  limitation). Discarded as a wind result; kept in `runs_rl/sac_style/v7_090M_goal10m_*`.
- **Comparison with SAC** (their numbers, U10): strict 160/160 through 36, 158 at 38, 154 at 40, 133 at 42, 113
  at 43; survived 160 through 40, 157 at 42, 156 at 43.
  - This is not like for like: SAC uses its wake drag (about 25% weaker head-on and diagonally, about 0.75 ×
    in equivalent shielded speed), weaker OU gusts and helper controllers.
  - PPO-final survives 50% of runs at U10 27.8 (u = 20 m/s at 1 m) and none from U10 34.7.
  - Even scaled by 0.75, SAC's 43 m/s U10 is about 23 m/s at 1 m in shielded-equivalent load, which is above
    PPO's 50% point. So SAC still looks more robust in this test, but their helpers and weaker gusts are
    confounders.
- Chart: `round3_results/presentation/sac_style_survival.png`.
## Task 5: presentation material (done except the fine-tune comparison)
`round3_results/presentation/`:

**Charts:**
- `fall_speed_baseline_vs_ppo.png`: baseline vs PPO-final, 4 directions, steady and gusts.
- `sac_style_survival.png`: PPO-final survival and strict pass vs U10, with SAC alongside. Labelled "different
  drag model, with helper controllers", with a footnote on the drag and gust differences.
- `drag_models_cd.png`: whole-robot Cd by heading for the five drag models, with the textbook band.
- `fall_causes.png`: fall causes by direction, baseline vs PPO-final (walking runs).

**`videos/`** (854×480, 25 fps, real time, blue arrow = wind):

| File | Length | Content |
|---|---|---|
| `ppo_calm.mp4` | 18 s | PPO-final, calm air |
| `ppo_side15.mp4` | 18 s | 15 m/s steady from the left; no fall |
| `ppo_head20.mp4` | 18 s | 20 m/s steady headwind; no fall |
| `ppo_gusts17.mp4` | 18 s | 17 m/s mean from the left with Dryden gusts; no fall within the clip |
| `ppo_fall_limit.mp4` | 17.5 s | headwind rising 0.5 m/s every 3 s from 20; falls at 23.5 m/s |
| `baseline_left12_fall.mp4` | 16 s | baseline (no training) walking; wind from the left reaches 12 m/s; falls 1.8 s later |

- The camera is perpendicular to the wind, so the arrow and the lean are visible. Clips end shortly after a fall:
  Playground's floor collides only with the feet, so a fallen body sinks through it.
- **Gait inspection** (from the earlier request): `runs_rl_videos/gait_inspect_v7_090M/`, side and front views,
  contact strip, ¼-speed replay, gait plots, `gait_stats.json`.
## Task 4 (part 2): the fix, rejected
**Fine-tune v8:** `runs_rl/wind/20261204-200248-stage3_v8_standleft`, 70M steps, 65 min, from PPO-final:
- 40% standing episodes, wind from the left with gusts in those, curriculum floor 12.5 m/s, lr 3e-5,
  plan-only randomization.
- Its training evaluation (15 m/s, mostly walking) improved: falls 38% → 16%, goals 33% → 56%, gait 2.9 clean
  touchdowns/s.

**Contract evaluation** of `checkpoints/000070123520`, same settings as PPO-final, in
`round3_results/contract_eval_v8_standleft/`. Fall speed in m/s:

| Case | PPO-final (v7) | v8 |
|---|---|---|
| Walk steady head / left / tail / right | 21.9 / 22.7 / 22.4 / 22.6 | 22.0 / 22.1 / 21.9 / 22.1 |
| Walk gusts head / left / tail / right | 17.1 / 17.4 / 16.8 / 16.7 | 16.7 / 16.9 / 17.0 / 16.7 |
| **Stand gusts from the left (target)** | 10.0 ± 6.8 | 11.8 ± 3.3 |
| Stand steady head / left / tail / right | 22.7 / 20.6 / 20.8 / 21.6 | **5.7** / 26.5 / **14.4** / 18.0 |
| Stand gusts head / tail / right | 16.9 / 16.8 / 16.7 | **4.9 / 9.4 / 7.6** |

**Verdict: rejected; PPO-final stays v7.**
- Walking with steady wind from the left dropped 0.6 m/s (limit 0.5); other walking cases dropped up to 0.5.
- Standing collapsed in 6 of 8 conditions. v8 learned to stand rigidly: 0.01-0.06 touchdowns/s, against 0.4-0.6
  for v7. It no longer steps to catch itself, so it tips at 5-9 m/s from the front, back and right.
- The target case improved only slightly (+1.8 m/s mean, still high spread).

**Limitation, documented:**
- When PPO-final stands for minutes in gusts, its stance can slowly widen and lean until a small push tips it.
- The stand-still reward, made stronger by more standing episodes, trades stepping recovery for rigidity.
- A real fix needs longer standing episodes (minutes) and a reward that keeps a normal stance width while still
  allowing recovery steps.

## Results summary

| Controller | Robot / sim | Drag | Walk, steady (head / left / tail / right) | Walk, gusts | Stand, steady / gusts | Assisted? |
|---|---|---|---|---|---|---|
| Baseline: Unitree pretrained, no training | unitree_rl_gym G1, MuJoCo CPU | shielded | 14.6 / 12.0 / 19.0 / 18.1 | 12.2 / 9.6 / 15.3 / 13.9 | step in place 15.2-18.6 / 11.9-14.9 | walk: heading controller |
| **PPO-final (v7, 90M)** | Playground G1, MJX | shielded (JAX port, within 1.4%) | **21.9 / 22.7 / 22.4 / 22.6** | **17.1 / 17.4 / 16.8 / 16.7** | 20.6-22.7 / 16.7-16.9 (left: 10.0 ± 6.8) | no (constant 0.6 m/s) |
| PPO v8 (standing fine-tune, rejected) | Playground G1, MJX | shielded | 22.0 / 22.1 / 21.9 / 22.1 | 16.7 / 16.9 / 17.0 / 16.7 | 5.7-26.5 / 4.9-11.8 | no |
| DIAL-MPC (seed 7) | sim_env G1, MuJoCo CPU | shielded | passes 8.2 m/s at the robot, fails 10.9 (vortex task) | | | no (fixed goal) |
| SAC (teammate, their test) | Isaac | wake (about 0.75× load head-on) | strict 160/160 through U10 36 (about 26 m/s at 1 m) | OU 15% | | yes (helpers) |

- All speeds are mean fall speed at 1 m over 5 seeds (contract protocol), except DIAL-MPC and SAC.
- **SAC-style test** (PPO-final, U10 = u / 0.72):
  - survived 160/160 through U10 9.7, 157 at 19.4, 82 at 27.8, 28 at 31.9, 0 from 34.7;
  - strict 91 / 49 / 0 at 0 / 9.7 / 19.4 (fails on lateral drift > 0.5 m).

## What failed or is limited
- **DIAL-MPC surface-drag comparison runs:** stopped on 12-03 and not rerun (only shielded results exist).
- **SAC-style "goal 10 m ahead" variant:** 0/160 survived in calm air. The policy cannot slow down or stop: it is
  stable only at its training command of 0.6 m/s. The contract evaluation therefore also uses 0.6, not 0.5 m/s.
- **SAC strict pass:** limited by lateral drift (median 0.47 m in calm air vs the 0.5 m limit); there is no path
  helper.
- **Standing fine-tune (task 4):** rejected (see above).
- **Fall classifier:** misses slow, minute-long posture drift; it only looks at the last second.

## Three points for the presentation
- **Wind training works, measured with the same drag model.** The trained PPO policy walks until about 22 m/s
  in steady wind from every direction (pretrained baseline: 12-19 m/s) and about 17 m/s in gusts (baseline:
  9.6-15.3), without helpers. The baseline's left-side weakness (feet crossing and tripping) is gone.
- **The drag model matters as much as the controller.** On one robot, our team's five drag models give a
  whole-body Cd from 0.55 to 3.1. Only the shielded per-part model sits in the textbook 1.0-1.3 range and
  reproduces the statue tipping speeds. Cross-team numbers need conversion (DIAL-MPC ×1.2-1.3, new SAC ×0.75
  head-on), or better, the same model, which is now available in sim_env.
- **The way it fails changed, and so did the remaining weak spots.**
  - The baseline falls by tripping over its own feet or saturating its 50 N m ankles.
  - The trained policy falls by plain tipping at its physical limit (drag about 0.25 × body weight).
  - What remains: it walks well only at its trained speed (0.6 m/s), and it slowly drifts into a wide stance when
    standing for minutes in gusts.
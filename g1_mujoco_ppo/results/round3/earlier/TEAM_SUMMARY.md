# Team summary: one wind benchmark for PPO, SAC and DIAL-MPC

Hi all. Our three controllers (PPO, SAC, DIAL-MPC) used different robots, drag models, wind heights and heading
conventions, so our numbers could not be compared. On the branch `benchmark-contract` (local, not pushed yet) I
added a common test contract, a drag cross-check, and tools so we can all report against the same rules.

## 1. The contract (`docs/benchmark_contract.md`, 1 page)

- **Wind speed is quoted at 1 m height, at the robot.**
  - Log profile (z0 = 0.03 m): u(1 m) = 0.60 × u(10 m).
  - SAC's power law (exponent 0.14): u(1 m) = 0.72 × U10.
  - Vortex: use the local speed at the pelvis, not the field peak.
- **Heading = where the wind comes from:** 0 = headwind, +90 = from the robot's left. SAC's airflow heading
  (0 = tailwind) converts as `(sac + 180) mod 360`.
- **Protocol:** walk 0.5 m/s straight (and step in place). Wind starts at 0.5 m/s and rises 0.5 m/s per level
  (1 s ramp), held 8 s steady or 20 s with Dryden gusts. 4 directions, 5 seeds. Fall = pelvis < 0.45 m or tilt
  > 60°. Report the fall speed (mean ± SD), F/mg and the overturning moment.
- **At least one unassisted run per controller:** no heading, path or speed helpers.

## 2. Drag cross-check (`docs/drag_crosscheck.md`)

Same robot (sim_env's G1), standing, 20 m/s. The textbook target is Cd 1.0-1.3 on the silhouette:

| Model | Cd (mean) | Verdict | Speed factor to the reference |
|---|---|---|---|
| shielded (MuJoCo baseline / PPO) | 1.05-1.32 (1.17) | in range; statue tip speeds match the textbook | 1 (reference) |
| surface (DIAL-MPC) | 1.16-2.51 (1.70) | too strong: hidden parts still get full pressure | ×1.1-1.3 |
| lumped (sim_env default) | 0.84-1.80 | no direction dependence | ×1.2 |
| old SAC torso | 1.45-3.09 | too strong | ×1.6 |
| new SAC wake | 0.55-1.29 (0.79) | too weak head-on and diagonally, about right side-on | ×0.75 (head/diag), ×1.0 (side) |

Example: a DIAL-MPC result at 10 m/s with surface drag carries the tipping load of about 11-13 m/s with shielded
drag.

## 3. What each person should run

- **DIAL-MPC:** `G1PhysicsEnv(drag_model="shielded")` and `python -m mpc ... --drag-model shielded` are new
  options. The defaults are unchanged; there is a test in `sim_env/tests/test_shielded_drag.py`.
  - First results (seed 7, max-wind task): passes at about 8 m/s at the robot, falls at about 11 m/s.
  - Please run 5 seeds, and if possible the contract's rising uniform wind with a fixed goal (unassisted).
- **SAC:**
  - Report U at 1 m (× 0.72) and convert headings.
  - If possible, add the shielded model to the Isaac environment; the parts table is
    `g1_mujoco_ppo/g1_wind/drag_parts_down.npz`.
  - Otherwise report the wake-model results with the factors above. Please send the wake model's
    centre-of-pressure height, so its moments can be checked.
- **Everyone:** write per-episode logs in `experiments/failure_analysis/log_format.py` format. Include
  `leg_contact` if you can. Then run `python -m experiments.failure_analysis.analyze <logs>` to classify falls:
  tipping, foot sliding, tripping or torque saturation.

## 4. Current numbers (contract units)

| Controller | Drag | Fall speed at 1 m (mean of 5 seeds unless noted) | Assisted? |
|---|---|---|---|
| Unitree pretrained, no training (MuJoCo baseline) | shielded | walk: steady 12.0 (left) - 19.0 (tail), gusts 9.6-15.3 | heading controller |
| PPO v7, trained today (MJX, Playground G1) | shielded | walk: steady 21.9-22.7, gusts 16.7-17.4, all four directions | no (constant command) |
| DIAL-MPC, seed 7 only | shielded | passes at 8.2 m/s at the robot, falls at 10.9 m/s (vortex, 10 m goal) | no (fixed goal) |
| SAC | wake / torso | not run here; convert with the factors above | ? |

Caveats:
- PPO ran on Playground's G1 in MJX at 0.6 m/s: it only walks stably at its training command. It has not been
  rerun on the CPU suite's robot yet.
- DIAL-MPC used the vortex task, not the rising uniform wind, and only one seed.
- Fall causes (`experiments/failure_analysis`):
  - Baseline: left-wind falls are feet crossing / tripping; tail and right winds saturate the 50 N m ankle pitch.
  - PPO: mostly plain tipping, some tripping in right winds, no torque saturation.

Details and the full log are in `STATUS.md` on the branch.

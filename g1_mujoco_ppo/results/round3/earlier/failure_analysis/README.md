# Fall analysis for any controller

`log_format.py` defines a simple per-episode `.npz` log, and `analyze.py` classifies how the robot fell. Any
controller (PPO, SAC, DIAL-MPC) that writes this format can be analysed the same way.

**Required arrays:**
- `t`: time
- `com`, `com_vel`: centre of mass and its velocity (`com_vel` is optional)
- `foot_pos`: left/right sole positions
- `foot_force`: normal contact forces
- `tau`, `tau_limit`: applied torques and their limits
- `wind`: wind at 1 m
- `mass`

**Optional arrays:**
- `leg_contact`: any contact between the legs. Log this if possible: it is the only direct evidence of tripping.
- `pelvis_z`, `tilt_deg`, `fall_time`, `tau_requested`, `foot_yaw`, metadata.

The file docstrings give the shapes and units.

```
python -m experiments.failure_analysis.analyze LOG_OR_DIR ... --output outputs/experiments/failure_analysis/falls.csv
python -m experiments.failure_analysis.adapters baseline <suite>/hf OUT_DIR --pattern "walk_uniform_a+90_w+0_s?.npz"
```

## Method

- **Fall time:** `fall_time`, else the first pelvis_z < 0.45 m or tilt > 60°.
- **Onset:** the start of the final CoM descent. The XCoM margin alone does not mark it: in strong wind the robot
  walks with its XCoM 0.3-0.5 m outside its feet for seconds.
- **XCoM margin:** as in `experiments/README.md` (Hof 2005), with soles as segments of half length 9 cm and radius
  3.5 cm.
- **Causes:** in [onset − 1 s, onset + 0.2 s], in this order:
  1. **tripping:** leg contact (needs `leg_contact`).
  2. **torque_saturation:** a leg joint at ≥ 98% of its limit for ≥ 10% of [onset − 1 s, onset].
  3. **foot_sliding:** a loaded sole slides at more than 0.3 m/s for at least 0.2 s.
  4. **feet_crossing:** soles within 9 cm horizontally; a possible trip when `leg_contact` is missing.
  5. **tipping:** none of the above.
- **Flags:** all flags are kept in the CSV (`flag_*`).

## Example: MuJoCo baseline (Unitree pretrained policy, no training), 40 walking runs

From `runs/suite_v4/hf`: 4 directions × steady/gusts × 5 seeds.

| Wind from | Steady | Dryden gusts |
|---|---|---|
| ahead | 3 feet crossing, 1 tipping, 1 saturation | 3 feet crossing, 1 tipping, 1 saturation |
| left | 5 feet crossing | 5 feet crossing |
| behind | 5 ankle-pitch saturation | 5 ankle-pitch saturation |
| right | 4 saturation (mostly left ankle pitch), 1 feet crossing | 5 saturation |

- **Wind from the left:** consistent with the baseline's contact study, where the left ankle and knee strike the
  right leg only with wind from the left.
- **Tail and right winds:** the 50 N m ankle-pitch limit saturates in the second before the fall. Hip roll does
  not.

## Example: PPO v7 (MJX, Playground G1), contract evaluation, 80 runs

Logs with the real leg-contact sensors (foot-foot, foot-shin) come from `Humanoidinwind/rl/contract_eval.py`.

| | tipping | tripping | foot sliding | torque saturation |
|---|---|---|---|---|
| walk, steady | 18 | 2 | 0 | 0 |
| walk, gusts | 13 | 5 | 2 | 0 |
| stand, steady | 14 | 2 | 4 | 0 |
| stand, gusts | 18 | 1 | 1 | 0 |

- Most falls are plain tipping, with the onset about 0.35 s before the fall.
- Tripping occurs mostly with wind from the right (6 of 10).
- No leg joint reaches its torque limit before the fall, unlike the baseline's ankle-pitch saturation.

These are heuristics. Confirm surprising labels with the log or a video.

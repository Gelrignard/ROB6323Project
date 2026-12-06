# Drag cross-check: one robot, one wind, five drag models

**Script:** `python -m experiments.drag_crosscheck.run`, then `python -m experiments.drag_crosscheck.factors`.
Outputs go to `outputs/experiments/drag_crosscheck/` (`results.csv/json`, `factors.json`).

**Setup:**
- **Robot:** sim_env's G1 (MuJoCo Menagerie; the DIAL-MPC robot), 33.3 kg. It stands still in the `stand`
  keyframe pose (legs straight, arms down), plus two walking poses (left foot forward; right foot lifted).
- **Wind:** uniform 20 m/s, headings every 45° (contract convention: wind comes from; 0 = head, 90 = left).
- **Cd** = drag along the wind / (½ρv² × silhouette area). The silhouette is rendered from upwind for each pose
  and heading: 0.264 m² head-on, 0.139 m² side-on.
- **Overturning moment:** about the ground point under the centre of mass. **Tip speed:** rigid statue, where the
  drag moment about the downwind support edge (foot contact spheres) equals m g d.

## Models

| Model | What it is | Where |
|---|---|---|
| shielded | per-part ellipsoid drag, shielding by wind angle, calibrated to Cd 1.15 (MuJoCo baseline / PPO) | `sim_env/shielded_drag.py` (new); matches the CPU original within 5% (`sim_env/tests/test_shielded_drag.py`) |
| surface | windward pressure on every visual-mesh triangle, Cp = 1, no shielding (DIAL-MPC) | `sim_env/surface_drag.py` |
| lumped | Cd 1.0 × 0.25 m² at the torso CoM (sim_env's `G1PhysicsEnv` default) | `sim_env/g1_physics.py` |
| sac_torso | old residual SAC: F = ½ × 1.225 × 0.43 × v² at the torso CoM | `g1_isaac_sac` |
| sac_wake | teammate's new wake model (Isaac Lab, not in the repo): static 20 m/s, 4-pose means | numbers given; moments estimated with the shielded centre-of-pressure height |

## Results, standing, 20 m/s

| Model | Drag head-on | Drag side-on | Drag at 45° | Cd range (mean) | F/mg head-on | Statue tip speed head / side / tail |
|---|---|---|---|---|---|---|
| shielded | 80.0 N | 45.1 N | 76.3 N | 1.05-1.32 (1.17) | 0.24 | 11.3 / 25.3 / 16.8 m/s |
| surface | 126.2 N | 85.6 N | 84.6 N | 1.16-2.51 (1.70) | 0.39 | 8.6 / 19.0 / 12.6 m/s |
| lumped | 61.2 N | 61.2 N | 61.2 N | 0.84-1.80 (1.11) | 0.19 | 10.6 / 17.6 / 15.6 m/s |
| sac_torso | 105.3 N | 105.3 N | 105.3 N | 1.45-3.09 (1.91) | 0.32 | 8.1 / 13.4 / 11.9 m/s |
| sac_wake | 46.5 N | 43.4 N | 43.3 N | 0.55-1.29 (0.79) | 0.14 | 14.9 / 25.7 / 21.9 m/s (estimated) |
| **textbook, Cd 1.0-1.3** | | | | **1.0-1.3** | | **11.1-12.6 / 25.5-29.0 / 16.4-18.7 m/s** |

Walking poses change little: shielded mean Cd 1.11 (both walking poses); surface 1.53-1.54. Head-on drag
changes by less than 4%.

**About tip speeds on this robot:** the head-on statue tips at about 11 m/s here, against 14.6 m/s on the
baseline's unitree_rl_gym G1. Head-on wind tips the statue backwards over its heels. On the Menagerie G1 the heel
spheres are only 5.3 cm behind the CoM with straight legs, against 11.7 cm to the toes. This is a robot geometry
difference, not a drag difference. The baseline robot's own statue (14.6 / 25.1 m/s) sat inside its own textbook
range (13.8-15.7 / 25.8-29.4) in the same way.

## Conversion factors (speed in model X → equivalent speed in the shielded model)

Same load at speed v in model X ⇔ shielded model at k × v.

| Model | k by force (head / 45° / side / tail) | k by tipping moment (head / 45° / side / tail) | Mean k (moment) |
|---|---|---|---|
| surface | 1.26 / 1.05 / 1.38 / 1.26 | 1.32 / 1.11 / 1.33 / 1.34 | **1.22** |
| lumped | 0.87 / 0.90 / 1.17 / 0.87 | 1.07 / 1.13 / 1.43 / 1.08 | 1.19 |
| sac_torso | 1.15 / 1.18 / 1.53 / 1.15 | 1.41 / 1.48 / 1.88 / 1.41 | 1.57 |
| sac_wake | 0.76 / 0.75 / 0.98 / 0.77 | same (moments estimated) | **0.81** |

Example: a DIAL-MPC run that survives 10 m/s with surface drag carries the tipping load of about 11-13 m/s in the
shielded model. A SAC wake-model result at 20 m/s corresponds to about 15-16 m/s shielded head-on, and about
20 m/s side-on.

## Conclusions

- **shielded:** Cd 1.05-1.32, inside the 1.0-1.3 target except +0.02 side-on. Statue tip speeds lie inside or
  just at the textbook range. Use it as the reference.
- **surface (DIAL-MPC):** too strong, Cd mean 1.70 and 2.51 side-on, because hidden parts (the far leg, the torso
  behind the arms) still get full pressure. Its drag is 1.1-1.9× the reference (1.6× head-on, 1.9× side-on).
  To compare, multiply DIAL-MPC wind speeds by about 1.3 (head, side, tail) or 1.1 (diagonals), or rerun with
  `drag_model="shielded"`.
- **lumped:** about right in total head-on (Cd 0.95) but has no direction dependence. Side-on it is 36% too
  strong, and it puts the load at the torso. Do not use it for wind tolerance.
- **sac_torso (old SAC):** CdA 0.43 m² is 1.6× the head-on silhouette, so it is too strong (Cd 1.45-3.1) and
  direction-independent. Tipping speeds come out 28-47% too low.
- **sac_wake (new SAC):** too weak head-on and diagonally (Cd 0.55-0.73, 25% below the 1.0 floor). Side-on it is
  close to the reference (Cd 1.27-1.29). SAC speeds should be multiplied by about 0.75 head-on and diagonally,
  and about 1.0 side-on. Its centre-of-pressure height was not given, so its moments and tip speeds are estimates.
- These factors convert loads, not controller behaviour. The reliable comparison is to run every controller with
  the same drag model; sim_env now offers `drag_model="shielded"` for that.

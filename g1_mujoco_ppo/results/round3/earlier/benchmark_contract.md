# Wind benchmark contract (PPO, SAC, DIAL-MPC)

All three controllers report against this contract, so their numbers can be put in one table. Anything that
deviates from it must be stated next to the result.

## Wind speed: quoted at 1 m height

| Source model | Conversion to the 1 m reference |
|---|---|
| Uniform wind (no height profile) | u(1 m) = u |
| Log profile, z0 = 0.03 m (MuJoCo baseline / PPO) | u(1 m) = ln(1/0.03) / ln(10/0.03) × u(10 m) = **0.60 × u(10 m)** |
| Power law, exponent 0.14, 10 m reference (SAC) | u(1 m) = (1/10)^0.14 × U10 = **0.72 × U10** |
| sim_env vortex (DIAL-MPC), no height variation | u(1 m) = local field speed at the robot (not the field peak) |

Report the speed **at the robot** (at the pelvis x-y position, at 1 m height), not a field peak or a scale factor.

## Heading: where the wind comes FROM, in the robot frame

0° = headwind, +90° = from the robot's left, -90° (270°) = from the right, 180° = tailwind.
- SAC uses the **airflow** direction with 0° = tailwind (the air moves along the robot's forward axis). Assuming
  the same counter-clockwise sense: `contract = (sac + 180) mod 360`. So SAC 0 → 180 (tail), SAC 90 (air moving
  to the robot's left) → 270 (from the right), SAC 180 → 0 (head), SAC 270 → 90 (from the left).
- DIAL-MPC's vortex has no fixed heading. Log the heading at the pelvis over time; report the heading at the fall.

## Protocol (from the MuJoCo baseline suite)

- **Task:** walk straight at 0.5 m/s, plus stepping in place (zero command). Each run starts from the same pose.
- **Wind schedule:** first level 0.5 m/s, then +0.5 m/s per level, 1 s linear ramp between levels. Each level is
  held for 8 s with steady wind and 20 s with Dryden gusts (MIL-HDBK-1797 low altitude: L_u = 23.1 m,
  sigma = 0.196 × mean, advected at the mean speed). Continue until the robot falls.
- **Directions:** 0, +90, 180, -90 degrees (head, left, tail, right).
- **Conditions:** steady and Dryden gusts. **Seeds:** 5 per case (seed changes the initial joint offsets,
  gait phase and gust sequence).
- **Fall:** pelvis height < 0.45 m, or pelvis up-axis · world-up < 0.5 (tilt > 60°). Physics step 2 ms, control
  20 ms.
- **Report per case:** fall speed (wind at 1 m of the level in which it fell) mean ± SD over seeds. Also at the
  last level survived: horizontal drag / weight (F / m g), and the overturning moment of the drag about the
  ground point under the centre of mass (N m, about the horizontal axis perpendicular to the wind).
- **Drag model:** state which (see `docs/drag_crosscheck.md`). The reference is the shielded, calibrated
  per-part model (whole-robot Cd 1.15 on the silhouette); `sim_env` exposes it as `drag_model="shielded"`.

## One unassisted run per controller

Report at least one run with **no helpers**. That means no heading controller, no path or goal re-targeting, and
no speed scheduling: a constant command (0.5 m/s straight, or zero) for a policy, a fixed goal for MPC. Assisted
runs may be reported too, labelled as assisted. Note: the existing MuJoCo baseline walking cases used a heading
controller (turn command = 1.5 × heading error), so they are **assisted**. Its stepping-in-place cases are
unassisted.

## Reconciling with experiments/README.md (DIAL-MPC max-wind / stability)

| Item | experiments/README.md | This contract | Conflict and resolution |
|---|---|---|---|
| Physics / control step | 2 ms / 20 ms | same | none |
| Upright | pelvis ≥ 0.45 m and up · z ≥ 0.5 | same | none. The old baseline used pelvis < 0.5 m (slightly stricter); new runs use 0.45 |
| Arena | flat 16 m × 10 m, leaving it = failure | open floor | a 0.5 m/s walk at the protocol's lengths covers 50-100 m. Use `floor_bounds` big enough, or count arena exits separately |
| Wind | static vortex, position-dependent, scaled by `--scales` | uniform, fixed direction, rising in levels | different fields. Report the local speed at the pelvis (`trials.csv` has the peak ambient speed at the CoM) |
| Speed label | field peak (12.04 m/s at scale 1) | speed at the robot, at 1 m | the robot rarely sees the peak; convert |
| Pass criterion | reach a 0.10 m goal disk, stay upright to 65 s | fall speed | report both when possible; the contract metric is the fall speed |
| Seeds | 7, 8, 9 (3) | 5 per case | use 5 seeds (for example 7-11) |
| Levels | scale grid 0, .25, .5, .75, 1 | 0.5 m/s steps | use `--peak-speeds-mps` with a fine grid or a rising-wind run |
| Capture-point margin | 20 ms grid, loaded contacts > 1 N, hull of contact points | same XCoM definition | none; use the same code (`experiments/failure_analysis`) |
| Drag | `surface` (no shielding, Cp = 1) | `shielded` reference | report which; the cross-check gives the conversion |

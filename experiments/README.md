# Comparing walking stability and wind tolerance

Use these protocols to compare DIAL-MPC, PPO and SAC under the same goal and physical wind field. The registered DIAL-MPC evaluation defaults to the legacy goal-steering walker with zero predicted load. The active wind-aware controller uses the same protocols when selected with `--controller-config mpc/configs/g1_steering_force.json`. Run the commands from the repository root after installing the project dependencies. Episode recordings, tables and reports are written under the Git-ignored `outputs/experiments/dial_mpc/` directory.

## Maximum tested wind speed

```powershell
.\.venv\Scripts\python.exe -m experiments.dial_mpc.max_wind --scales 0 .25 .5 .75 1 --seeds 7 8 9
```

To evaluate the active wind-aware controller and keep the registered legacy recordings available, use a separate result directory.

```powershell
$windAware = 'outputs/experiments/dial_mpc/max_wind_wind_aware'
python -m experiments.dial_mpc.max_wind --scales 0 .25 .5 .75 1 --seeds 7 8 9 --controller-config mpc/configs/g1_steering_force.json --output $windAware
```

Each trial starts from the same pose and aims for a point 10 m along world +x from the initial pelvis. A trial passes if the pelvis enters the 0.10 m goal disk while upright and the robot stays upright and inside the arena through the 65 s limit. Arrival can occur before the limit. A fall after arrival counts as a failure. Record the first upright entry time, survival time and failure reason for each trial.

The sweep scales the project's static vortex. At scale 1 its field-wide peak air speed is `sqrt(12² + 1²) ≈ 12.04 m/s`, reached at a radius of 12 m from the vortex center. The robot encounters a position-dependent speed along its route. Positive scales use distributed surface drag, and the zero-scale baseline disables aerodynamic loading. The controller receives robot state and has no access to the wind field or applied loads. To specify absolute field peaks, replace `--scales ...` with, for example, `--peak-speeds-mps 0 3 6 9 12`.

By default every seed must pass at a level. `max_wind/trials.csv` lists each trial's outcome, peak ambient speed at the robot's center of mass and peak aerodynamic force. `levels.csv` gives the success count at each field peak. `summary.json` identifies the highest tested passing level and the next higher tested failure when available. It flags incomplete grids and cases where a higher level passes after a lower one fails. A pass at the top of the grid leaves the upper limit open.

## Capture-point stability

Use the recordings from the same wind sweep to measure stability on the **same episodes**. This avoids running the controller twice.

```powershell
$cases = Get-ChildItem outputs/experiments/dial_mpc/max_wind/runs -Recurse -Filter experiment_trial.json | ForEach-Object { $_.Directory.FullName }
.\.venv\Scripts\python.exe -m experiments.dial_mpc.stability --runs $cases
```

For an active-controller sweep, collect the `experiment_trial.json` files from `$windAware/runs` and pass those case directories to `--runs`. To run stability independently, use `python -m experiments.dial_mpc.stability --scales 0 .25 1 --seeds 7`. Both entry points accept `--output` for a different directory under `outputs/`, and `--runs` for explicit recorded case directories. When scoring existing wind trials, supply the matching grid, seeds and task settings.

At each 20 ms control frame, including the initial and terminal frames, compute the nominal capture point `c_xy + v_xy / sqrt(g/h)`. Here `c` and `v` are the whole-body center of mass and its velocity, and `h` is its height above the flat floor. Form the convex hull of foot–floor contact points with individual normal force above 1 N. The signed distance to the hull boundary is positive inside, zero on the boundary and negative outside. For one contact point or a line segment, use the negative Euclidean distance to that point or segment. With no loaded foot contact, the margin is undefined. Wind affects the measured state and contacts. The formula uses the nominal gravity model and does not predict a wind-adjusted capture boundary.

`stability/frames.csv` records each frame's time, capture point, support size and signed margin in metres. `stability/episodes.csv` reports the **mean, maximum and 95th percentile** over valid frames, plus the 5th percentile, valid/empty frame counts and episode outcome. Maximum and p95 describe the more favorable frames. Read them alongside the lower tail, time survived and goal outcome, especially for episodes ending in an early fall.

## Matching PPO and SAC trials

- Use the same G1 pose and velocity at reset. The 10 m benchmark uses a flat 16 m × 10 m arena and a 2 ms physics step. Add `(68, 45)` m to arena coordinates `(x, y)` when evaluating the wind field centered at `(50, 50)` m on the world map. Match the surface drag and wind grid, and record any differences between environments.
- Use the same upright criteria (pelvis height at least 0.45 m and pelvis local up-axis dot world up at least 0.5), goal-entry and termination rules. Log each controller's observations of wind and the actual control frequency. Compute the comparison metric on a common 20 ms time grid using only loaded foot contacts.
- Use the same declared evaluation seeds and success fraction. For DIAL-MPC the seed changes controller sampling in a fixed wind field. Record how the policy or environment uses each seed for PPO and SAC, including deterministic evaluations that repeat the same trial.
- Report the per-episode margins and the per-level pass counts. Keep evaluator code under `experiments/` and generated files under `outputs/experiments/<method>/`.

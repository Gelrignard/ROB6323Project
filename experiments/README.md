# Comparing walking stability and wind tolerance

## Ten-second crosswind comparison

Use one recording per controller and wind speed for all three experiments. Walk along world **+X** with a uniform side wind blowing toward **+Y**. The fixed ambient wind speeds are **0, 3, 6, 9, 12, 15, 20, 25, 30 and 35 m/s**. Start a fresh episode at each level, apply the chosen wind from reset, and walk for **10 simulated seconds** or until failure. The default is one episode per level. Extra episodes can use separate identifiers. MuJoCo, Isaac Lab and different aerodynamics implementations can all submit results.

| Folder | Run from the repository root | Output |
|---|---|---|
| [wind_sweep](wind_sweep/run.py) | `python -m experiments.wind_sweep.run` | Runs both MPCs once per speed and writes a small episode record and frame table for each attempt. |
| [experiment_1_resilience](experiment_1_resilience/process.py) | `python -m experiments.experiment_1_resilience.process` | `limits.csv` gives the highest observed passing crosswind per method. `trials.csv` and `levels.csv` retain failures, errors, repeats and untested levels. |
| [experiment_2_velocity](experiment_2_velocity/process.py) | `python -m experiments.experiment_2_velocity.process` | `forward_velocity_vs_wind.png`, individual trial velocities in `trials.csv`, and per-speed counts and means in `levels.csv`. |
| [experiment_3_margin](experiment_3_margin/process.py) | `python -m experiments.experiment_3_margin.process` | `frames.csv`, `episodes.csv`, and `by_speed.csv` with maximum, mean and 95th percentile nominal capture-point margins in metres. |

Use the project Python environment for MPC. To try one level, run `python -m experiments.wind_sweep.run --methods current_mpc --speeds 9`. The project G1 DIAL-MPC baseline (`g1_demo.json`) tracks its straight gait. The published wind-aware controller (`g1_steering_force.json`) tracks a target 2 m ahead in world +X. Each starts from its preset's initial pose with zero velocity and uses its own configured forward speed. MPC passes a trial when it finishes upright, advances along +X, and records a landing after liftoff from each foot. The table compares the achieved speeds of the selected presets.

`--current-config PATH` selects a newly tuned preset. In the checkout containing the crosswind-recovery controller, use `--current-config mpc/configs/g1_crosswind_recovery.json`. Use a separate `--data` directory for each tuning version to keep results identifiable. The runner records the selected configuration in each episode and reuses matching completed attempts. Use `--seed` for additional MPC episodes.

Experiment 1 can also use extra levels to refine a limit, e.g. `--speeds 17.5` after a pass at 15 and a failure at 20. The default sweep uses just the ten agreed speeds.

The default recording directory is `outputs/experiments/crosswind/recordings/`. The MPC frame table saves the pelvis trace, nominal margin, whole-body CoM position and velocity, and the loaded contact coordinates used for the margin. An interrupted trial can restart. If a completed attempt recorded an execution error, its reason is preserved. Use a new data directory to retry that attempt with a corrected setup.

Give the recording directory, or another directory containing all four methods' submissions, to each processor with `--data PATH`. Each processor writes to its own folder under `outputs/experiments/crosswind/results/` and accepts `--output PATH`. Run the processors again when results arrive. Processing uses saved files and never reruns a controller.

### What to send from PPO or SAC

Make one folder per episode anywhere under the recording directory, e.g. `ppo/wind_9/seed_7/`. Supply the following two files. The episode record alone is sufficient for experiment 1.

**1. `episode.json`** identifies the attempt. This example records a completed walk.

```json
{"method": "ppo", "wind_mps": 9, "episode": "7", "status": "passed", "elapsed_s": 10.0}
```

Use `dial_mpc`, `current_mpc`, `ppo` or `sac` as the method. Record `passed` for a 10 s upright walk with forward progress, `failed` for a fall or failure to walk, and `error` for a simulator or controller error. For an early termination, set `elapsed_s` to the actual simulated time. An optional `reason` records what happened. Leave untested levels without an episode file. A failed trial at 8 s is still a failure even though it reached the end of the measurement window.

**2. `frames.csv`** contains one row per frame, with elapsed simulation time in seconds. The simplest export uses the following columns.

| Column | What to record |
|---|---|
| `time_s` | Time since reset, strictly increasing. Include frames covering 2 through 7 s. |
| `x_m` | World +X pelvis position in metres, for experiment 2. |
| `signed_margin_m` | Per-frame nominal capture-point margin in metres, positive inside the loaded foot-contact hull. Leave the value blank on frames with no loaded contacts. |

If the simulator can export contacts more easily than margins, replace `signed_margin_m` with `com_x_m,com_y_m,com_z_m,com_vx_mps,com_vy_mps,loaded_contacts_xy_m`. Use whole-body CoM, its height above the flat ground, and its world-frame horizontal velocity. The last field is a JSON array of world XY positions for foot–ground contacts carrying more than 1 N of normal force, e.g. `[[0.1,0.2],[0.1,0.3]]`. Use a CSV writer to quote the array and `[]` for no contacts. The processor computes `CoM_xy + velocity_xy / sqrt(9.81 / height)` and the signed Euclidean distance to the convex hull boundary. A point or segment has zero margin on it and negative margin elsewhere. A velocity-only or margin-only recording can omit the other metric's columns.

### Reading the results

Experiment 1 reports the **highest tested pass**, with its number of passes and attempts. A pass at 35 m/s leaves the upper limit open. A missing run or a simulator error supplies no evidence of walking failure.

Experiment 2 uses signed forward velocity `(x(7) - x(2)) / 5`, with linear interpolation between neighboring frames when needed. Sideways drift never increases this measure. Failed runs remain in the trial table and have no velocity point. Repeats at one speed contribute one velocity each to the mean over scored walks.

Experiment 3 scores frames in the **inclusive 2–7 s window** of passed walks. It reports the maximum, arithmetic mean and 95th percentile over frames with a defined margin. Repeats contribute equally to each per-speed statistic. The mean describes the measurement window as a whole. Maximum and p95 describe its more favorable frames.

## Earlier 65-second vortex protocol

Use these protocols to compare DIAL-MPC, PPO and SAC under the same goal and physical wind field. The registered DIAL-MPC evaluation defaults to the legacy goal-steering walker with zero predicted load. The active wind-aware controller uses the same protocols when selected with `--controller-config mpc/configs/g1_steering_force.json`. Run the commands from the repository root after installing the project dependencies. Episode recordings, tables and reports are written under the Git-ignored `outputs/experiments/dial_mpc/` directory.

### Maximum tested wind speed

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

### Capture-point stability

Use the recordings from the same wind sweep to measure stability on the **same episodes**. This avoids running the controller twice.

```powershell
$cases = Get-ChildItem outputs/experiments/dial_mpc/max_wind/runs -Recurse -Filter experiment_trial.json | ForEach-Object { $_.Directory.FullName }
.\.venv\Scripts\python.exe -m experiments.dial_mpc.stability --runs $cases
```

For an active-controller sweep, collect the `experiment_trial.json` files from `$windAware/runs` and pass those case directories to `--runs`. To run stability independently, use `python -m experiments.dial_mpc.stability --scales 0 .25 1 --seeds 7`. Both entry points accept `--output` for a different directory under `outputs/`, and `--runs` for explicit recorded case directories. When scoring existing wind trials, supply the matching grid, seeds and task settings.

At each 20 ms control frame, including the initial and terminal frames, compute the nominal capture point `c_xy + v_xy / sqrt(g/h)`. Here `c` and `v` are the whole-body center of mass and its velocity, and `h` is its height above the flat floor. Form the convex hull of foot–floor contact points with individual normal force above 1 N. The signed distance to the hull boundary is positive inside, zero on the boundary and negative outside. For one contact point or a line segment, use the negative Euclidean distance to that point or segment. With no loaded foot contact, the margin is undefined. Wind affects the measured state and contacts. The formula uses the nominal gravity model and does not predict a wind-adjusted capture boundary.

`stability/frames.csv` records each frame's time, capture point, support size and signed margin in metres. `stability/episodes.csv` reports the **mean, maximum and 95th percentile** over valid frames, plus the 5th percentile, valid/empty frame counts and episode outcome. Maximum and p95 describe the more favorable frames. Read them alongside the lower tail, time survived and goal outcome, especially for episodes ending in an early fall.

### Matching PPO and SAC trials

- Use the same G1 pose and velocity at reset. The 10 m benchmark uses a flat 16 m × 10 m arena and a 2 ms physics step. Add `(68, 45)` m to arena coordinates `(x, y)` when evaluating the wind field centered at `(50, 50)` m on the world map. Match the surface drag and wind grid, and record any differences between environments.
- Use the same upright criteria (pelvis height at least 0.45 m and pelvis local up-axis dot world up at least 0.5), goal-entry and termination rules. Log each controller's observations of wind and the actual control frequency. Compute the comparison metric on a common 20 ms time grid using only loaded foot contacts.
- Use the same declared evaluation seeds and success fraction. For DIAL-MPC the seed changes controller sampling in a fixed wind field. Record how the policy or environment uses each seed for PPO and SAC, including deterministic evaluations that repeat the same trial.
- Report the per-episode margins and the per-level pass counts. Keep evaluator code under `experiments/` and generated files under `outputs/experiments/<method>/`.

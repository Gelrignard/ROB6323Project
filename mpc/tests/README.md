# G1 DIAL-MPC validation and ablations

Run these commands from the repository root with the project dependencies installed. All run data, plots, videos and comparison tables belong in the Git-ignored top-level `outputs/` tree.

| Controller | Preset | Walking reference and rollout forces |
| --- | --- | --- |
| Project G1 baseline port | [g1_demo.json](configs/g1_demo.json) | Precomputed straight walking reference, zero external force in rollouts |
| Legacy goal steering | [g1_steering.json](configs/g1_steering.json) | Recomputes the next foot placement toward the goal, zero external force in rollouts |
| Active wind-aware goal steering | [g1_steering_force.json](../configs/g1_steering_force.json) | Same steering rule, six horizontal torso pushes centered on an estimate from robot motion |
| Crosswind recovery | [g1_crosswind_recovery.json](../configs/g1_crosswind_recovery.json) | Adjusts touchdown width using lateral motion and inferred push. Scores forward progress, foot placement and balance during drift. |

The upstream paper's humanoid example uses the Unitree H1. The G1 controllers above were implemented for this project. See the [algorithm provenance](../UPSTREAM.md) and [walking method](../../docs/dial_mpc.md).

## Find the first fall as side wind increases

The default for this test is the crosswind recovery preset. At every 20 ms update, the target is `(p+10, 0)` for current pelvis position `(p, q)`. World +X is forward and task `y=0` is the line through the initial pelvis parallel to +X. Uniform wind along world +Y starts at zero for 2 s, then increases by 2 m/s every 1.30 s. All presets experience the same wind schedule regardless of their cadence. The trial ends at the first physical failure or after the 40 m/s stage. The output identifies the last stage completed upright and the highest completed stage with net forward progress and a recorded landing from each foot. The stage table reports signed forward and sideways displacement separately.

```powershell
python -m mpc.tests.rising_side_wind
python -m mpc.tests.rising_side_wind --controller-config mpc/configs/g1_steering_force.json
python -m mpc.tests.rising_side_wind --seed 7 --cap-mps 18 --final-hold-s 10
```

To reproduce the target comparisons, use `--lookahead-m` with 2, 5 or 10. The default `--straight-line` keeps the target on the starting line. With `--follow-pelvis`, the target moves sideways with the robot to `(p+d, q)` for lookahead `d`. The 10 and 15 m/s gait checks used the earlier `(p+2, q)` target.

```powershell
python -m mpc.tests.rising_side_wind --seed 7 --cap-mps 10 --final-hold-s 6.5 --lookahead-m 2 --follow-pelvis
python -m mpc.tests.rising_side_wind --seed 7 --cap-mps 15 --final-hold-s 6.5 --lookahead-m 2 --follow-pelvis
python -m mpc.tests.rising_side_wind --seed 7 --cap-mps 18 --final-hold-s 10 --lookahead-m 2 --straight-line
python -m mpc.tests.rising_side_wind --seed 7 --cap-mps 18 --final-hold-s 10 --lookahead-m 5 --follow-pelvis
```

## Test a fixed wind speed over a 10 m walk

The active force-observed controller walks toward a point 10 m ahead along world +X. A spatially uniform, steady wind blows along world +Y from the first physics step. The speed argument is the ambient air speed in m/s. Surface drag remains active even at 0 m/s, so the moving robot still experiences drag in still air. The controller estimates the horizontal load from its motion. Only the simulated environment receives the prescribed wind speed.

```powershell
python -m mpc.tests.side_wind --speeds 0 2 4 6 --seed 7
```

A run passes when the robot enters the 0.10 m goal disk upright and stays on its feet inside the test area through 65 s. The report lists every outcome, the highest tested passing speed for the selected seed, and the next higher tested failure if available. Reusing the same settings reuses completed recordings. Raw cases go under `outputs/dial_mpc/side_wind/speed_<v>_mps/seed_<seed>/side_wind/` and the JSON summary for each speed selection goes under `outputs/dial_mpc/side_wind/reports/`.

## Run the two reference controllers

The project G1 baseline port follows a precomputed forward gait. Its four-second straight-walking demonstration uses the `g1_demo.json` preset without a goal offset.

```powershell
python -m mpc --cases calm --duration 4 --seed 7 --controller-config mpc/tests/configs/g1_demo.json --output outputs/dial_mpc/validation/straight_gait
```

The legacy walker steers its reference toward an explicit world-frame goal while its internal simulations assume zero external force. Run the 10 m version in the full vortex with the following command. The physical case directory is `$legacy/tornado`.

```powershell
$legacy = 'outputs/dial_mpc/force_steering/scale_1/seed_7/legacy'
python -m mpc --cases tornado --duration 65 --seed 7 --goal-offset 10 0 --wind-scale 1 --controller-config mpc/tests/configs/g1_steering.json --output $legacy
```

## Compare goal steering with and without force prediction

The pair shares a 10 m goal, a 0.10 m arrival radius, a 65 s trial limit, 16 sampled motions plus the incumbent and the DIAL weighted update. The simulator applies distributed surface drag. Only the active controller estimates an equivalent torso force from its command and resulting motion.

After running the legacy case above, generate the active controller's recording, score both runs and render their walking trajectories.

```powershell
$legacy = 'outputs/dial_mpc/force_steering/scale_1/seed_7/legacy'
$active = 'outputs/dial_mpc/force_steering/scale_1/seed_7/feedback_force/tornado'
python -m mpc.force_steering --scales 1 --seeds 7
python -m mpc.tests.steering_audit --legacy "$legacy/tornado" --feedback $active --output outputs/dial_mpc/validation/full_wind_audit
python -m mpc.tests.compare_wind --study force_steering --wind-scale 1
```

On a checkout with the archived legacy full-speed walk, pass `outputs/dial_mpc/steering_validation/straight_wind/tornado` to `--legacy` to reuse it. The audit writes `summary.json`, `matched_paths.csv`, `predictions.csv` and per-frame and per-episode stability tables to `--output`. The audit checks the plant, task and initial state, then compares goal progress, lateral drift, actuator work and signed capture margin. On each recorded walk, it replays the same executed commands from the same states with either zero force or the inferred force. It scores world lateral velocity and pelvis tilt after 20 ms and 400 ms. Future recorded commands are used for this conditional prediction check. The force estimate at each starting state uses only motion and commands up to that time.

## Six-wind MPC walking comparison

The six-wind and force-observer experiments in this section and the next use the goal-steering *tracking* objective, which scores time-indexed feet, center-of-mass and joint targets. For the earlier goal-progress controller and the rollout-only comparison, see [Direct point-goal walking](#direct-point-goal-walking).

Run a paired 10 m trial in the full-strength vortex, score the recordings, and render the two walking trajectories from the repository root.

```powershell
.\.venv\Scripts\python.exe -m mpc.tests.six_wind --cases original matched_zero six_wind wide_zero
.\.venv\Scripts\python.exe -m mpc.tests.six_wind --report-only --cases original matched_zero six_wind wide_zero
.\.venv\Scripts\python.exe -m mpc.tests.compare_wind
```

In this historical comparison, the case key `original` denotes the legacy goal-steering tracker with zero predicted load. The straight-walking G1 baseline port uses the separate `g1_demo.json` preset. All four cases below share the same G1, goal-steering walking reference, goal and plant. The full-strength evaluation vortex drives distributed drag on the robot. The controller observes time, pose and velocity. The six-wind planner draws three horizontal world-frame directions independently at each control update and pairs each with its opposite, using speeds of 2, 6 and 10 m/s. Its random stream is separate from action sampling. For each assumed wind, the planner computes horizontal drag from the observed torso velocity and holds that force at the torso center of mass throughout the 0.40 s prediction. The six winds are shared by all candidates and both DIAL refinements for that update.

| Case | Candidate motions per refinement, including incumbent | Predicted winds per candidate | Executed motion |
| --- | ---: | ---: | --- |
| `original` | 17 | 1, zero load | DIAL weighted mean |
| `matched_zero` | 20 | 1, zero load | Lowest-cost final candidate |
| `six_wind` | 20 | 6 | Final candidate with lowest mean cost over the six winds |
| `wide_zero` | 120 | 1, zero load | Lowest-cost final candidate |

DIAL uses the weighted update between refinements in every case. Only the first 20 ms command is sent to the plant, followed by a new observation and replanning. `six_wind` evaluates 120 trajectories per refinement, 240 per ordinary update and 480 at startup. `matched_zero` keeps the same candidate count and selection rule as `six_wind`. `wide_zero` keeps the same rollout budget.

The recordings are under `outputs/dial_mpc/six_wind/<case>/tornado/`. In each best-sample case, `planner.json` records how many of the assumed winds led to a predicted fall for each candidate. For the chosen motion it also records the outcome in each wind. `comparison.json` checks that plant, goal, seed and start matched and reports predictions made within one horizon of termination. Each prediction assumes the chosen sequence continues for the whole horizon. The executed robot replans every 20 ms. `walking.mp4` compares the legacy goal-steering tracker with the six-wind controller on a shared simulation clock.

For the forecast audit, a predicted fall uses the same pelvis height and tilt limits as the plant at each 20 ms frame. The walking objective still uses its existing fall penalty based on whole-body center-of-mass height and torso orientation. The recorded net drag in `comparison.json` is measured during evaluation and is available only for analysis after the run.

`ground_paths.png` shows the two recorded pelvis paths relative to the start and the 10 m goal. To regenerate the figure when the video already exists, run `python -m mpc.tests.compare_wind --plot-only`.

## Force estimated from robot motion

This experiment keeps the 10 m goal and full-strength distributed surface drag on the evaluation robot. The planner uses a horizontal force acting at the torso as its approximation. It estimates that force from successive robot observations and the joint targets it sent. Surface loads from the evaluation plant are available to the offline scoring script only.

```powershell
.\.venv\Scripts\python.exe -m mpc.tests.six_wind --cases six_wind zero_center_force feedback_force
.\.venv\Scripts\python.exe -m mpc.tests.six_wind --report-only --cases six_wind zero_center_force feedback_force
.\.venv\Scripts\python.exe -m mpc.tests.compare_wind --study feedback_force
```

The three controllers use 20 candidate motions and six force scenarios per motion at each refinement. `six_wind` is the earlier controller with independent wind directions. `feedback_force` centers its scenarios on the estimated force. `zero_center_force` runs the same estimator and uses the same rule for uncertainty, but centers its six forces at zero. This last comparison isolates the effect of using the inferred direction and magnitude. The walking objective, robot model, steering and replanning interval are shared. The two controllers can experience different local wind after their paths diverge.

Every 20 ms, the estimator replays the preceding joint command from the preceding observed state. Five short model predictions (the previous estimate and ±4 N along each horizontal axis) measure how applied force changes base and joint velocities. A regularized least-squares fit over at most five observed intervals estimates a constant horizontal push. It starts at zero and limits the estimate's magnitude to 40 N. The six planning hypotheses form a hexagon around the center, with a radius from 1.5 to 15 N depending on model fit and sensitivity to force. These are engineering bounds. The five short estimator predictions are additional to the 120 predictive trajectories per DIAL refinement.

Generated recordings, comparisons and the video go under `outputs/dial_mpc/feedback_force/`. The estimator's force is expressed in world-frame newtons. The actual load acts across the whole robot and can include a net moment, so a single equivalent torso force can differ from the measured net aerodynamic force.

Score any saved recording with the command below. `ctrl[i]` is the command applied before observation `i`. The offline audit estimates the force from this recorded history before reading aerodynamic loads for scoring. It reports both agreement with the just-completed 20 ms interval and prediction error over the next 20 ms interval. For a zero-load trial, use the RMS magnitude of the inferred force to measure false detections.

```powershell
.\.venv\Scripts\python.exe -m mpc.tests.force_audit --recordings outputs/dial_mpc/feedback_force/feedback_force/tornado outputs/dial_mpc/feedback_force/six_wind/tornado
```

`audit/force_hypotheses.png` compares the estimated push and the six sampled forces with the next interval's measured surface drag. The shaded range is the spread of the six sampled forces along each axis. If the audit includes several feedback-controller recordings, use `--plot-recording` to select one for the figure.

## Direct point-goal walking

This reproduces the earlier `PointGoalController` with `objective="point_goal_work"` and low effort weight `0.01`. Every 20 ms the controller receives joint and base pose and velocity. A straight IK walking motion supplies nominal joint commands. It samples 64 perturbations plus the incumbent on the 12 leg targets. It scores each predicted motion on squared horizontal distance to the **single fixed goal**, pelvis height, tilt, falling and mean absolute actuator power. It also scores the distance at the end of the 0.40 s horizon. Timing and lateral deviation from a reference trajectory carry no tracking cost. The 0.18 m/s setting shapes the proposals. The robot may slow down or drift and still score well if it stays upright and approaches the goal.

The experiment reuses the gait and sampling settings in [`g1_demo.json`](configs/g1_demo.json). Selecting `point_goal_work` bypasses its tracking weights, including `com_xy`, `velocity` and `foot_xy`. The active cost is defined in [point_goal.py](../point_goal.py).

`baseline` reproduces the pilot's independent no-load rollouts. `feedback_force` evaluates each of those candidate commands under six hypothetical torso forces centered on the estimate from observed robot motion. Both arms retain the pilot's weighted DIAL update, with three refinements per update and six at startup. The physical robot experiences the same full-strength distributed surface wind in both cases. A 0.10 m disk scores upright arrival; evaluation continues until failure or the time limit. The short goal is 0.50 m (4 s limit). The long goal is 10 m (65 s limit). Both use the original normalization of distance by 0.50 m.

```powershell
.\.venv\Scripts\python.exe -m mpc.tests.point_goal_rollouts
.\.venv\Scripts\python.exe -m mpc.tests.point_goal_rollouts --report-only
.\.venv\Scripts\python.exe -m mpc.tests.compare_wind --study point_goal_short
.\.venv\Scripts\python.exe -m mpc.tests.compare_wind --study point_goal_long
```

Recordings, walking videos and per-task comparisons are under `outputs/dial_mpc/point_goal_rollouts/`. The older `current_wrench` demo in `outputs/dial_mpc/archive/` used measured link loads and a different, forward-walking objective.

To test whether the force observer reports a push during unforced 10 m walking, disable wind on the simulated robot while keeping both planning configurations. The observer still estimates a force and the planner still tests six possible pushes. The audit compares its estimates with the applied force recorded at each physics step.

```powershell
.\.venv\Scripts\python.exe -m mpc.tests.point_goal_rollouts --tasks long --no-wind
.\.venv\Scripts\python.exe -m mpc.tests.point_goal_rollouts --tasks long --no-wind --report-only
$run = 'outputs/dial_mpc/point_goal_rollouts/long/no_wind'
.\.venv\Scripts\python.exe -m mpc.tests.force_audit --recordings "$run/feedback_force/calm" "$run/baseline/calm" --output "$run/observer_audit"
```

# DIAL-MPC walking on the Unitree G1

The fixed-goal controller uses online goal steering and a motion-based force observer. Every 20 ms it receives robot time, generalized position and generalized velocity. It evaluates 16 perturbed leg-command sequences plus the incumbent over a 0.40 s horizon. For each sequence it simulates the same six possible horizontal forces acting at the torso. The forces form a hexagon around the estimate inferred from recent observed motion and executed joint commands. The evaluation simulator applies distributed aerodynamic loads over the moving robot and keeps its wind field private.

DIAL averages the six costs per candidate, computes the weighted update and applies the first command of the final plan. It performs two refinements per ordinary update and four at startup. This takes 204 optimization rollouts per ordinary update, plus six checks of the final weighted plan. CPU simulation waits for planning at each update.

## Crosswind recovery

The [crosswind preset](../mpc/configs/g1_crosswind_recovery.json) gives the swing foot a nominal lateral separation of 0.28 m at touchdown. When a new step starts, the reference adjusts its landing point using the observed lateral pelvis velocity and the estimated horizontal force. An upwind shift of the center-of-mass reference helps the walker oppose the push. The stance foot stays planted in the reference. Actual contact and slip result from the simulated dynamics.

The optimizer draws 40 new leg-command sequences per refinement and also evaluates its incumbent. Each of the 41 candidates sees the same six inferred pushes. The tuned objective penalizes forward speeds below 0.055 m/s over a preview containing swing, leaves lateral travel free, and scores upright posture, height, and foot placement relative to the center of mass. A predicted drop in pelvis height or excessive tilt increases cost before the physical fall threshold. The nominal gait uses 0.48 s footsteps, and the 0.40 s planning horizon is unchanged.

For continuous walking, the crosswind runner updates the target to `(p+10, 0)` every 20 ms. Here `p` is the current pelvis position along world +X, and `y=0` is the line through the initial pelvis parallel to +X. The target keeps advancing as the robot walks. A sideways drift turns the requested heading back toward the starting line. To reproduce the 18 m/s hold and compare other target rules, see the [uniform crosswind check](../mpc/tests/README.md#find-the-first-fall-as-side-wind-increases).

The shared [wind sweep](../experiments/wind_sweep/run.py) supplies its own `(p+2, q)` target for the current MPC, including when it loads the crosswind recovery preset.

## Run the fixed-goal controller

```powershell
python -m mpc --video
python -m mpc.force_steering --scales 1 --seeds 7
```

The native command uses [g1_steering_force.json](../mpc/configs/g1_steering_force.json), a 10 m goal, 65 s trial limit, seed 7 and a quarter-speed vortex by default. The goal is a 0.10 m disk relative to the initial pelvis, and the robot continues after first upright entry until trial end. The sweep defaults to quarter- and half-speed vortices. The full-wind command above writes `outputs/dial_mpc/force_steering/scale_1/seed_7/feedback_force/tornado/`. Run and audit instructions for the [baseline and legacy steering controllers](../mpc/tests/README.md) are separate from the [cross-method evaluation protocols](../experiments/README.md).

The original paper's humanoid example uses the Unitree H1. The G1 baseline is the project's independent CPU adaptation of selected DIAL optimizer operations. Our walking reference, geometry, objective and wind treatment are specific to the G1 implementation. [Implementation provenance and upstream source](../mpc/UPSTREAM.md).

## Historical straight-walking trials

The following four-second trials used the project G1 baseline port with a precomputed straight walking reference and zero predicted external force.

In the **calm** case, the robot walks with native MuJoCo physics. Aerodynamic drag
is completely disabled (`drag_model="none"`), there is no wind provider or
disturbance callback, and wind scale is zero. Gravity, actuators, contacts and
friction remain active. It is not the same condition as still air with a
surface-drag model enabled.

The native calm trial and the moderate random-pulse trial
completed. The retained full configured vortex trial failed after 2.40 s.
The controller, initial state and seed 7 are unchanged. Archived local
comparison videos and results are under
`outputs/dial_mpc/unknown_disturbances/`; the new calm source data are under
`outputs/dial_mpc/native_calm/calm/`.

| Case | Executed / requested time | Forward travel | Planar velocity RMSE | Walking check |
| --- | --- | --- | --- | --- |
| Native calm, aerodynamics off | 4.00 / 4.00 s | 0.517 m | 0.233 m/s | Passed |
| Six random joint/link pulses | 4.00 / 4.00 s | 0.510 m | 0.230 m/s | Passed |
| Full configured vortex | 2.40 / 4.00 s | 0.109 m | 0.880 m/s | **Failed** |

In the wind trial, pelvis height reached 0.440 m and crossed the 0.45 m
termination limit. The tilt limit was not crossed. Lateral drift was
1.337 m and peak modeled aerodynamic force was 25.58 N. The failure belongs
to this G1 adaptation, load-free prediction model and 64-sample/three-refinement
planning configuration; it is not a general impossibility result for DIAL-MPC.
Native calm recorded exactly zero aerodynamic and injected loads across
2,000 physics steps. Minimum pelvis height was 0.726 m and mean planning time
was 0.770 s per 0.02 s interval. The moderate-impact, large-impact and wind
trajectories are retained without rerunning or retuning. These are offline,
single-seed demonstrations, not a broad robustness or real-time benchmark.

The local files `outputs/dial_mpc/archive/assets/unknown_disturbances/comparison.mp4`
and `outputs/dial_mpc/archive/results/g1_unknown_disturbances.json` preserve the
earlier **still-air** condition, which recorded 0.042 N peak aerodynamic
drag. Its 0.502 m / 0.245 m/s calm result is historical and must not be
relabeled as native calm. Previous canonical local comparison files are
preserved in `outputs/dial_mpc/unknown_disturbances/before_native_calm/`.

The earlier files `outputs/dial_mpc/archive/assets/comparison.mp4` and
`outputs/dial_mpc/archive/results/g1_demo.json` are **historical privileged-load
demonstrations**. Their planner could read the latest aerodynamic link
wrenches. They remain useful records of that different experiment, but do
not validate the active wind-aware controller.

## What the paper does

Xue et al., [Full-Order Sampling-Based MPC for Torque-Level Locomotion Control
via Diffusion-Style Annealing](https://arxiv.org/abs/2409.15610), optimize
control sequences by rolling out full robot dynamics. The objective may
include contact-dependent, nonlinear and nonsmooth terms; no dynamics
linearization is required.

Each planning cycle samples noisy candidate control sequences, evaluates
their costs, and moves the nominal sequence toward low-cost candidates:

```text
candidate[k] = nominal + noise[k]
weight[k] ∝ exp(-cost[k] / temperature)
updated_nominal = sum(weight[k] * candidate[k])
```

DIAL adds two annealing schedules to this MPPI-style update: exploration
shrinks across refinement iterations, and near-term actions receive less
noise than distant actions. Receding the horizon lets future actions undergo
many refinements before execution. The broad-to-narrow search addresses the
coverage/convergence tradeoff of fixed-noise sampling. “Diffusion-inspired”
does not mean a trained denoising network is used; simulation-based weighted
updates provide the refinement.

The official implementation uses action knots, quadratic interpolation,
sample-standardized rewards and softmax weighting. We preserve these
features. See [algorithm provenance](../mpc/UPSTREAM.md) for the pinned
upstream revision and exact numerical differences.

## How the G1 port works

- `mpc/dial.py` implements the two annealing axes and weighted update. Its
  noise standard deviation is
  `sigma * horizon_decay**(K-j) * trajectory_decay**i`, with refinement index
  `i`, knot index `j`, and final knot index `K`.
- `mpc/controller.py` evaluates candidates using threaded native MuJoCo
  rollouts of the full floating-base G1, including contacts, gravity and
  force-limited PD actuator dynamics. This is not reduced-order prediction.
- `mpc/reference.py` supplies a smooth CoM/foot reference and inverse-kinematic
  joint targets as a prior. The default optimizer searches residual targets
  on the 12 leg actuators; the remaining actuators follow reference targets.
  The model still contains all 29 actuators and full articulated dynamics.
- Costs track CoM position/velocity, torso orientation, feet and joint pose,
  while penalizing residual actions, stance-foot slip and falling. These are
  G1 adaptation choices, not an assertion that the paper used this exact cost.
- The runtime controller input is a `RobotObservation(time, qpos, qvel)`.
  It reconstructs prediction state from those values using independent
  simulation data. Only the chosen joint targets are applied to the real
  plant; its positions and velocities are never replaced by IK or predicted
  states after initialization.

The official H1 “torque” path also samples position references and computes
bounded PD torques. Our plant uses its native position-PD actuators, with
their gains, damping, force bounds and integration timestep reproduced in
the planning model. The actuator implementation/rate is a stated port
difference, not a claim that raw torque actions and position targets are
interchangeable.

The synchronous controller uses `freeze_first=False`, allowing the action
about to be executed to be optimized immediately. The optimizer also
supports upstream's frozen-first-knot convention. Both real and planning
paths apply physical actuator target limits, including spline overshoot.

## Strict unknown-disturbance interface

The planner receives only `RobotObservation(time, qpos, qvel)` at each update.
Its independent nominal model and fixed task/reference configuration are
known; the physical environment object is not retained by the controller.
The following simulator quantities are not controller inputs:

- aerodynamic or injected force/torque measurements;
- wind velocity, field parameters or access to the field provider;
- random event schedules, targets, amplitudes or future event times;
- plant solver acceleration warm starts or other solver-internal state.

Prediction starts with a zero solver warm start. The baseline predicts zero
external load. The active wind-aware controller estimates a horizontal force
from past robot motion and predicts under six possible torso loads.
The prior action sequence is still shifted and refined between MPC updates;
this optimizer warm start is distinct from the excluded physics-solver
warm start. The former `wind_prediction="current_wrench"` mode is removed;
old configurations requesting it are rejected rather than silently granted
force access.

For the disturbed cases, the physical plant integrates surface drag and/or
random loads at every 0.002 s step. Native calm disables both completely.
The experiment runner logs loads, and the renderer uses them for drag
visualization when aerodynamics is enabled. Logging and drawing a force
does not feed it to the planner. Each planning mode updates its actions
after observing the robot state at the next 20 ms control interval.

`qpos` and `qvel` currently come from noiseless simulation state. They include
floating-base pose and velocity, so this remains an ideal state-estimation
assumption. A physical robot needs an estimator to supply those quantities.
Unknown external loads do not imply that all state-estimation and sim-to-real
issues have been solved.

## Run and inspect physical cases

The [experiment instructions](../experiments/README.md) give the commands
for capture-point stability and maximum tested wind speed. Both experiments
write their measurements under the repository's ignored `outputs/` directory.

### Steer toward a ground goal

Both the active controller and the legacy goal-steering tracker use the following foot-placement rule. The separate [direct point-goal experiment](../mpc/tests/README.md#direct-point-goal-walking) scores distance to one goal, posture and effort. It uses the gait to propose joint commands and has no time-indexed position or velocity tracking cost.

Supply `--goal-offset DX DY` to plan steps toward a world-frame displacement
from the initial pelvis. Positive `DX` points along the original forward axis
and positive `DY` points left from the default starting pose. For example,
these commands run an off-axis trial and plot its executed ground trajectory.

```powershell
.\.venv\Scripts\python.exe -m mpc --cases calm tornado --duration 6 --controller-config mpc/tests/configs/g1_steering.json --goal-offset 0.5 0.25 --wind-scale 0.25 --output outputs/dial_mpc/turn
.\.venv\Scripts\python.exe -m mpc.plot_steering outputs/dial_mpc/turn/calm
```

For the long straight test, use `--goal-offset 10 0 --duration 65` and a fresh
output directory. The runner grows the physical floor to fit the goal. Without
a goal offset in either the CLI or the configuration, the controller uses the
original precomputed straight reference. The steering example uses 16 noisy
candidates per refinement, four refinements on startup, and two per update.

The `g1_steering_force.json` configuration targets 10 m and applies the same
steering rule and weighted DIAL update. Each candidate is scored in six
possible force conditions inferred from observed robot motion. See the
[paired 10 m validation](../mpc/tests/README.md#compare-goal-steering-with-and-without-force-prediction).

The steering layer updates at scheduled step boundaries. From the observed
pelvis position and heading it points toward the goal, limits the change in
heading per step, and places the next swing-foot target relative to the
measured stance foot. Forward step length is capped by both the nominal step
length and the remaining distance. A heading error shortens the step by the
positive part of its cosine, so a goal behind the robot initially calls for
turning in place. The swing clearance and alternating rhythm come from
the walking gait. The reference includes torso heading, feet, center of mass
(CoM), and joint targets obtained by inverse kinematics. The DIAL optimizer
tracks that reference using full-body rollouts every 20 ms of simulated time.
Only the first joint command is applied. Wind reaches the physical robot
and influences subsequent observations. The guidance rule uses no wind map.

Set `max_turn_per_step` (radians) in the controller JSON to adjust the turn
limit. `--goal-radius` defaults to 0.10 m. Inside the goal disk the guidance
requests standing at the next step update. The summary reports first upright
entry and terminal distance separately, and recording continues until timeout
or physical failure. Use `goal_success` for arrival. The legacy
`walking_success` check scores sustained walking along world +x.

Each case saves the measured pelvis motion in `trajectory.npz` and the
successive local CoM previews in `planner.json` (`planned_com_xy_m`). The
plot shows one preview per nominal step alongside the integrated pelvis path.
The CoM and pelvis are different physical points.

#### Legacy steering results with zero force in rollouts

These legacy steering trials use the same initial pose, seed 7, a 0.10 m goal radius,
and the sampling budget in `mpc/tests/configs/g1_steering.json`. Wind scales multiply
wind speed. The surface model calculates the resulting force on the moving
robot. In the no-wind trials aerodynamic loading is disabled. All trajectories below use
integrated pelvis positions, including the final state on a fall.

The stability metric uses horizontal extrapolated CoM relative to the convex
hull of loaded foot contacts at each frame. Positive margin is inside the
hull. The episode mean, maximum, and 95th percentile use frames with at least
one loaded foot contact. This is the nominal capture-point metric in wind.

| Goal offset (m) | Condition | First upright entry (s) | Final distance to center (m) | Capture margin mean / max / p95 (cm) |
| --- | --- | ---: | ---: | --- |
| (0.50, +0.25) | No applied wind | 3.56 | 0.059 | −1.45 / 8.87 / 8.20 |
| (0.50, +0.25) | 25% vortex wind speed | 3.56 | 0.057 | −0.96 / 8.48 / 8.03 |
| (0.50, −0.25) | No applied wind | 4.14 | 0.094 | −2.41 / 8.50 / 8.02 |
| (10, 0) | No applied wind | 51.38 | 0.022 | −3.26 / 8.50 / 7.40 |
| (10, 0) | 25% vortex wind speed | 52.12 | 0.062 | −3.09 / 8.48 / 7.46 |
| (10, 0) | 100% vortex wind speed | Fell at 2.72 | 9.802 | −9.36 / 8.49 / 8.27 |

The 10 m calm and quarter-speed vortex trials stayed inside the goal disk
after first entry for the remaining 13.62 s and 12.88 s, respectively.
Mechanical work to first entry was 4.87 kJ in calm air and 5.43 kJ in the
quarter-speed vortex. Under full vortex loading the pelvis drifted 1.46 m
sideways and crossed the tilt limit. Peak aerodynamic force was 25.58 N
in that run and 1.96 N in the quarter-speed 10 m run.

The three off-axis trials lasted 6 s. With the same initial state and seed,
reversing the sign of the goal's lateral component in calm air changed the
final lateral displacement from +0.204 m to −0.220 m. The left and right
trajectories include the lateral sway of individual steps.

The fixed-camera video compares three six-second recordings with the same
initial state, sampling settings and zero external loads. The project G1
baseline follows its straight reference and finishes 0.887 m forward and
0.042 m to the right of the starting pelvis. The other two panels show the
requested point goals relative to that same start. The local video is
`outputs/dial_mpc/steering_video_audit/g1_original_vs_steering.mp4`.

The support schedule depends on elapsed time. At 2.66 s in the 100% vortex
run, the steering rule used the right sole's horizontal position as its
support point. The recorder showed both feet out of contact, with the left
sole 5.7 cm and the right sole 12.4 cm above the floor. The robot crossed
the tilt threshold 0.06 s later. The three 10 m trials are shown in
`outputs/dial_mpc/steering_video_audit/g1_10m_walking_comparison.mp4`.

The recorded trajectories are plotted in `outputs/dial_mpc/steering_validation/steering_validation.png`.
The local `outputs/dial_mpc/steering_validation/results.json` includes
individual run directories, actuator work, capture margins, replay errors,
and final continuous time in the goal disk. The recordings and per-frame
capture data are under `outputs/dial_mpc/steering_validation/`.

### Run the straight walking baseline

From the repository root with the existing project environment:

```powershell
.\.venv\Scripts\python.exe -m mpc --cases calm random tornado --duration 4 --controller-config mpc/tests/configs/g1_demo.json --wind-scale 1 --disturbance-strength 0.2 --video --output outputs/dial_mpc/new_run
.\.venv\Scripts\python.exe -m mpc.compare outputs/dial_mpc/new_run/calm outputs/dial_mpc/new_run/random outputs/dial_mpc/new_run/tornado --output outputs/dial_mpc/new_run/comparison.mp4
```

Each case writes `summary.json`, `planner.json`, `trajectory.npz` and a model
snapshot; `--video` renders the recorded physical states. Use a new output
directory for each experiment. The renderer does not impose a successful
trajectory or hide a failure. Native calm renders an opaque robot without
force arrows. In the other cases, surface drag arrows represent aerodynamic
forces only, with 50% robot opacity.

Useful arguments are `--controller-config <JSON>`, `--seed`, `--wind-scale`
(multiplies velocity), `--disturbance-strength` and `--surface-patches`.
Controller settings include samples, horizon, refinement iterations, knot
count, action scale, active actuators and cost weights. External load access
is excluded by the observation interface, not selected as a tuning option.
The random-case default uses 20% of the 150 N/20 N m/30 N m configured maxima;
report the actual saved strengths/events rather than calling every run a
large-disturbance test.

Summaries report completed duration, physical progress, foot lift/landing
events, velocity error, failure and planner wall time. Passing the duration
alone does not count as walking. The initial project walking check requires
forward progress, at least one landing per foot and low velocity RMSE. It is
a diagnostic criterion, not a validated locomotion benchmark definition.

## Limits and comparison protocol

This implementation runs **synchronously and offline on CPU**: simulated time
waits for planning. Compare measured planner latency with the 0.02 s control
interval before making any real-time claim. The upstream paper's GPU results
do not establish this port's timing or performance.

Compare calm, random-load and field conditions using the same model,
controller configuration and initial state. Keep failure cases. The surface
pressure model is approximate and the terrain is currently flat; these runs
do not establish CFD fidelity, rescue-terrain performance or sim-to-real
transfer. Later comparison with RL must also match actuation and disclose
the ideal full-state estimation used here. All external impacts remain
unknown to this controller.

# Wind-Resistant Unitree G1 — MuJoCo Baseline and PPO

This project investigates **wind-resistant humanoid locomotion** in simulation using the **Unitree G1**. It is the MuJoCo side of a broader study of reinforcement learning and model predictive control for keeping a humanoid upright in extreme wind.

It has two parts. The **baseline** runs Unitree's pretrained G1 walking policy, frozen, in **MuJoCo** and measures the wind speed at which it falls. The **training** part uses **MuJoCo Playground (MJX)** and **brax PPO** to train a policy that walks to a goal in wind.

Both parts share one wind model: per-part aerodynamic drag on the robot's 36 body parts, corrected for **shielding** (a part hidden behind another part gets less drag) and calibrated to a whole-body drag coefficient of 1.15, with an optional height profile and Dryden gusts.

## Main files

- `train_wind.py` — Train the wind goal-reaching policy (PPO, asymmetric actor-critic).
- `play.py` — Play back a saved checkpoint at a chosen wind level and save a video.
- `diagnose.py` — Roll out a checkpoint and report what ends the episodes.
- `gait_check.py` — Gait check for a Playground G1 joystick checkpoint.
- `wind_suite.py` — Baseline experiments: the frozen Unitree policy in rising wind.
- `wind_suite_analysis.py` — Statistics and plots for a baseline suite.
- `verify_drag.py` — Compare the JAX drag port with the CPU drag model.
- `export_drag_parts.py` — Export the drag model and reference forces for the JAX port.
- `g1_wind/` — Wind models, shielding tables, environments, and the baseline robot.
- `tests/` — CPU-level checks for core components.
- `report/` — Scripts that build the project report, and the report PDF.

Other scripts: `wind_circle_experiment.py`, `gait_analysis.py` and `compare_turn_direction.py` are the earlier circle-walking study. `train.py`, `view.py` and `live_view.py` are an earlier Stable-Baselines3 attempt that is no longer used.

Two modules in `g1_wind/` also run as programs:

    python -m g1_wind.shield --arms down bent out up    # build the shielding tables
    python -m g1_wind.circle_unitree --wind --arms down  # watch the baseline robot in a side wind

## Setup

Run everything from this folder.

1. Clone the two public repositories the code loads robot models and the pretrained policy from:

       git clone https://github.com/unitreerobotics/unitree_rl_gym.git
       git clone https://github.com/google-deepmind/mujoco_menagerie.git menagerie

   `unitree_rl_gym` is needed for the baseline. `menagerie` is needed only by the unused Stable-Baselines3 scripts.

2. Install the packages for the part you want:

       pip install -e .[baseline]    # baseline experiments (MuJoCo, PyTorch)
       pip install -e .[train]       # MJX training (JAX, brax, MuJoCo Playground)

   The training code was written against the **MuJoCo Playground 0.1** interface. It does not run on Playground 1.x.

3. Run the checks:

       pip install -e .[test]
       pytest

## Demo

Best trained policy (`stage1_v4_warm`), walking to a goal. Red pole: goal. Blue arrow: wind.

- [No wind](media/play_wind0.mp4)
- [10 m/s wind](media/play_wind10.mp4)
- [15 m/s wind](media/play_wind15.mp4)

Drag model check, JAX port against the CPU model: [media/drag_verification.png](media/drag_verification.png)

## Status

This is a **research prototype**. Training was stopped at 20M steps and the wind curriculum never left its first level (0–5 m/s), so gusts and hurricane-level winds were not trained. Evaluated at a fixed 15 m/s, the best policy reached the goal in 16% of episodes and fell in 82%. The trained policy has not yet been run through the baseline suite, so there is no like-for-like comparison with the frozen Unitree policy.

Results so far are in [runs_rl_results/README.md](runs_rl_results/README.md).

**Dependencies:** MuJoCo, PyTorch and `unitree_rl_gym` for the baseline; JAX, brax and MuJoCo Playground for training. Experiment data, training runs, checkpoints and most videos (about 52 GB) are not included in this repository.

# License and third-party notice

The code, results and report in this repository were written for the ROB-GY 6323
wind-resistant humanoid course project. They are shared for teaching and research use.
(Add a license of your choice here, e.g. MIT, before publishing.)

## Separate projects, not included here, under their own licenses

This repository does **not** contain code from the projects below. You download them
yourself (see README.md), and they remain under their own licenses:

- **unitree_rl_gym** (https://github.com/unitreerobotics/unitree_rl_gym): provides the
  Unitree G1 MuJoCo model and the pretrained walking policy `motion.pt` used by the
  baseline. Licensed by Unitree Robotics under its own license (BSD-3-Clause at the time of
  writing; check that repository).
- **MuJoCo Playground** (https://github.com/google-deepmind/mujoco_playground): provides
  the G1 environment that `rl/g1_wind_goal.py` builds on, and downloads the G1 model from
  **MuJoCo Menagerie** (https://github.com/google-deepmind/mujoco_menagerie). Licensed by
  Google DeepMind under Apache-2.0 (Menagerie models carry their own per-model licenses).
- MuJoCo, MJX, JAX, Brax and the other Python packages in the requirements files are
  installed from PyPI under their own licenses.

The checkpoint in `checkpoints/ppo_v7_090M/` was trained in this project: its actor was
initialised from a MuJoCo Playground G1 joystick policy that we trained ourselves.

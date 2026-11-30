"""Wind models and environments for the Unitree G1 wind study (MuJoCo / MJX).

Modules
  wind            MuJoCo ellipsoid drag setup, ramping wind, Beaufort names
  wind_field      per-part wind field for the CPU baseline: shielding, log profile, Dryden gusts
  shield          wind shielding tables and drag calibration
  circle_unitree  Unitree's pretrained G1 walking policy in MuJoCo (the frozen baseline)
  wind_mjx        the same drag model in JAX for MJX training
  g1_wind_goal    MuJoCo Playground task: walk to a goal in wind
  g1_env          earlier Gymnasium environment (Stable-Baselines3 attempt, no longer used)

Nothing is imported here, so the CPU modules work without JAX and the MJX modules without PyTorch.
"""

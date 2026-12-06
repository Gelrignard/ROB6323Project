# Wind-resistant Unitree G1 — direct SAC (14 actions)

Independent Soft Actor-Critic (SAC) locomotion and wind-adaptation experiment in Isaac Lab 3.0 / Newton MJWarp. The policy directly produces all 14 normalized actions (12 leg joints and waist roll/pitch). There is no PPO teacher, residual action blending, or external walking checkpoint.

The reconstructed Playground G1 has 29 joints; the other 15 joints are position-held. Existing prepared MJCF/USD assets, joint manifest, ground-collision corrections, distributed aerodynamic model, PyTorch twin-Q SAC, video recording and GPU configuration are retained. This is a reconstruction, not proof of equivalence to the teammate's unpublished robot configuration.

## Update the existing folder

Extract the update archive **inside** `~/isaac/g1_wind_sac_14dof`, not alongside it. Existing `robot_assets/`, `runs/`, and `.venv` are not included or overwritten. Remove obsolete PPO/residual sources explicitly after updating (see the migration instructions accompanying the archive). Older PPO and residual SAC checkpoints cannot be loaded by this version. No need to regenerate a working robot asset.

## Train from scratch in calm air

From `~/isaac/IsaacLab`:

```bash
uv run --extra video \
    --with-editable ../g1_wind_sac_14dof \
    python ../g1_wind_sac_14dof/train_sac.py \
    --stage calm \
    --max_runtime_minutes 120
```

Default: 256 environments, 0.5 m/s forward command, 4-frame history (336 inputs), 14 actions, 4 SAC updates per step, 1,048,576 replay slots, video every 1,000 steps and checkpoint every 2,500 steps. The time limit excludes initialization. Rewards retain the velocity-tracking family, with upright penalty restored to -1 and a configurable low-pelvis penalty. Neither two hours nor the default reward settings guarantee a viable gait.

## Validate the nominal controller

```bash
CALM_CKPT="$(find ../g1_wind_sac_14dof/runs/pure_sac/calm -name 'sac_*.pt' -type f -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)"

uv run --extra video \
    --with-editable ../g1_wind_sac_14dof \
    python ../g1_wind_sac_14dof/evaluate_sac.py \
    --checkpoint "$CALM_CKPT" \
    --wind_speeds 0 \
    --num_envs 16 \
    --steps 1000 \
    --seed 42 \
    --video --video_at_wind 0 --video_length 1000
```

Inspect the video and `summary.csv`/`rollouts.csv`. Proposed acceptance criteria: at least 95% of initial rollouts survive, mean forward speed >=0.4 m/s, RMSE <=0.25 m/s, mean pelvis height >=0.65 m and visibly stable alternating gait. This is a screening heuristic, not a guarantee of robust locomotion. Evaluation measures the first rollout per environment (no completed-episode censoring bias); kinematic metrics stop at termination. Zero wind disables aerodynamic forces, matching calm training.

## Wind adaptation (only after the calm policy walks reliably)

```bash
uv run --extra video \
    --with-editable ../g1_wind_sac_14dof \
    python ../g1_wind_sac_14dof/train_sac.py \
    --stage wind \
    --init_checkpoint "$CALM_CKPT" \
    --max_runtime_minutes 120 \
    --gate_start_mps 4 --wind_max 42
```

The same direct SAC actor and critics are warm-started from the calm SAC checkpoint; the replay buffer, optimizers, entropy temperature, curriculum and RNG state start fresh. This is not exact resumption. Wind promotion counts eligible episodes that meet survival, mean forward velocity, tracking error and pelvis-height criteria. Wind speed is nominal at 10 m. The pressure-box aerodynamic approximation is unchanged and is not a validated mesh-level model. The 42 m/s ceiling is a target, not a demonstrated result.

Compare a wind-trained checkpoint with the calm SAC checkpoint using `evaluate_sac.py --checkpoint "$WIND_CKPT" --baseline_checkpoint "$CALM_CKPT" --wind_speeds 0 5 10 15 20 25 30 35 42 --num_envs 16 --steps 1000` and optional video flags. Use matching conditions when comparing with the teammate's PPO results; different wind fields and training objectives remain limitations.

## Files

- `train_sac.py`, `evaluate_sac.py`: training and fixed-horizon evaluation
- `g1_wind_sac_14/`: robot config, wind environment, direct SAC, replay and locomotion gates
- `prepare_robot.py`, `convert_robot.py`, `check_foot_colliders.py`: original asset preparation with contact fixes
- `calibrate_aero.py`: static proxy drag diagnostics
- `tests/`: CPU unit tests

New outputs are separated by experiment stage under `runs/pure_sac/` within the same folder. Keep historical runs for research provenance; delete them only if no longer needed. GPU simulation, gait quality and exact robot equivalence remain to be validated for the new controller.

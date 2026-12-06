# Leg collision update (pure SAC)

Install in the existing `g1_wind_sac_14dof` directory. No PPO or new project folder.

This change activates the source model's two thigh capsules, two shin capsules and two foot boxes. It requests self-collision on conversion, adds explicit exclusions for same-leg proxy pairs, and preserves all joint limits, masses, inertias, gains, actions and wind settings. These are approximate upstream collision proxies, not exact visual mesh geometry. Changing collision geometry/filtering alters the simulated dynamics; document the revision in any comparison with the teammate's model.

A soft reward penalizes signed knee and ankle lateral separation below 0.10 m in the pelvis-heading frame (weight -0.5). Training logs include signed separations and instantaneous crossing fraction; an episode with reversed ordering for over 1% of steps is not a locomotion success. These are gait indicators, not exact geometric intersection tests. The existing feet-slip reward remains in place.

Run from `~/isaac/IsaacLab` after extracting the patch into the existing project:

```sh
uv run --with mujoco --with-editable ../g1_wind_sac_14dof python ../g1_wind_sac_14dof/prepare_robot.py
uv run --with-editable ../g1_wind_sac_14dof python ../g1_wind_sac_14dof/convert_robot.py
uv run --extra video --with-editable ../g1_wind_sac_14dof python ../g1_wind_sac_14dof/check_leg_contacts.py --steps 150 --video
```

The diagnostic checks finalized Newton model shape filters and contact force during a short zero-action rollout. A successful filter check is not proof of zero visual mesh penetration or good locomotion. If conversion or diagnostic fails, stop and inspect the output. Do not start long training without checking the video, geometry and contact forces.

Old checkpoints remain on disk but are intentionally rejected by the changed robot contract. Start pure SAC anew after confirming physics, since previously learned motions exploited a different collision model. The patch does not overwrite `runs/` or downloaded upstream repositories.

```sh
uv run --extra video --with-editable ../g1_wind_sac_14dof python ../g1_wind_sac_14dof/train_sac.py --stage calm --max_runtime_minutes 120
```

CPU tests and syntax checks only in the build environment; live USD conversion, Newton simulation, and policy convergence not verified.

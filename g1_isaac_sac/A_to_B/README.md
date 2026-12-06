# A-to-B navigation — frozen 14-DoF SAC (MuJoCo)

Straight-line point-to-point evaluation of the Isaac Lab-trained Step 81 SAC actor transferred to MuJoCo. The learned policy is frozen; the external waypoint navigator supplies velocity commands. No PPO teacher or MPC is used in these experiments. Step 117 mesh-wake aerodynamic implementation is reused, not duplicated.

## Results (2026-12-06)

| Stage | Trials | First entry | Official success | Falls |
| --- | ---: | ---: | ---: | ---: |
| Original baseline, seed 701 | 2 | 1/2 | 1/2 | 1 |
| Heading / heading + braking, seed 701 | 4 | 4/4 | 4/4 | 0 |
| Paired random-wind comparison, seeds 702–706 | 15 | 15/15 | 15/15 | 0 |
| Extended post-entry hold screen, seeds 701, 702, 705 | 4 | 4/4 | 0/4 | 0 |

Heading + braking is the selected first-entry navigation variant (6/6 random-wind trials, including the development seed). All three controllers passed 5/5 additional seeds; a higher generalized success probability has not been established. The hold-screen success criterion differs from first entry: it requires a final continuous 2 s inside 0.35 m at planar speed <=0.15 m/s, after 5 s of post-entry observation. All four hold tests failed that stricter criterion, despite reaching B and surviving. The active position-hold controller is experimental and has no supplied closed-loop results.

Common protocol: A=(0,0) m, B=(8,0) m, nominal 0.5 m/s, 40 s limit, 0.35 m goal radius, 500 Hz physics, 50 Hz control, friction 0.6, calm or randomized reference wind with 8–25 m/s targets (not a guaranteed minimum instantaneous wind), 3 s wind-target period. All packaged trials are obstacle-free.

## Layout

- `source/`: original baseline, heading/braking, hold diagnostic and experimental active-hold Python sources; exact original bytes.
- `scripts/`: original experiment runners plus a non-overwriting source installation helper.
- `results/`: original per-trial configurations, result JSONs, telemetry/wind CSVs, NPZ traces, logs and available stage summaries. `all_trials.csv` is a derived cross-stage index. Failed trials retained.
- `audit/`: historical offline audits, package provenance and SHA-256 manifest. Historical pre-run audit files are retained unchanged, so their simulation status describes the time they were created.

## Reproduction in the original research environment

The package is a submission subfolder, not a standalone simulator. It requires the original working project (`~/isaac/g1_wind_sac_14dof` by default), its `G1script/Step117/g1_step117_ordered_crosswind.py` and downstream aerodynamic dependencies, `robot_assets/g1.xml` and meshes, and a matching prepared Step 81 actor export under `Sim2Sim` (`actor_step81.ts`, `isaac_contract.json`, `actor_export.json`, `mujoco_model.json`, `actor_test_vectors.npz`). The original runners use the IsaacLab virtual environment and CUDA device. See per-trial configuration and packaging audit for hashes. The actor and robot files are not duplicated in this folder.

From this folder:

```bash
sha256sum -c audit/SHA256SUMS.txt
bash scripts/install_sources.sh
bash scripts/run_sac_ab_v2.sh
# Optional additional stages (run independently):
bash scripts/run_sac_ab_multiseed.sh
bash scripts/run_sac_ab_hold_screen.sh
# Experimental, not yet validated:
bash scripts/run_sac_ab_hold_control.sh
```

The installation helper checks all existing destination files before copying missing files. It refuses to overwrite a differing source. Set `ROOT`, `PY`, or `PREP` as needed for the original runners. Outputs remain in the working project, not in this GitHub folder. Set `RECORD_VIDEO=1` for video capture. For original baseline only, use the original source with `--no-obstacles --distance 8 --speed .5 --seconds 40 --seed 701 --wind-period 3 --friction .6 --device cuda:0` and either `--min-wind 0 --max-wind 0` or `--min-wind 8 --max-wind 25`, with the required `--root`, `--prepared` and new `--out` paths.

## Scope and limitations

No videos were supplied in the review ZIPs, so they are not included. Earlier mapped-obstacle A-to-B results were not supplied in the available archives. No Step 123/124 DIAL results are included, since they are a separate branch. No new simulation was executed for this packaging operation. Do not report stationary arrival or real-world wind resistance as validated. The package preserves original local paths in raw logs for reproducibility.

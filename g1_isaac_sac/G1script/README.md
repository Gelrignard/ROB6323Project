# G1 active research scripts (Step 76)

This is the active companion directory for the Isaac Lab pure SAC 14-DoF wind-resistance project. Keep this directory flat at `~/Downloads/G1script`. All retained Python files and the wake fixture are byte-identical to their supplied sources. Step 76 was added from the previously delivered script; it was not in the incoming ZIP.

## Entry points

- `g1_retention_campaign_76.py`: next automated retention training and validation campaign.
- `g1_retention_train_75B.py`: earlier 2048-step retention pilot.
- `g1_fast_validation_75.py`: earlier gated evaluation campaign.
- `g1_overnight_74_3.py`: shared evaluator and overnight campaign.
- `g1_survival_train_74_2A.py` and `g1_survival_eval_74_2B.py`: matched historical control experiments retained for comparison.
- Other Python files: pinned numerical/aerodynamic helpers.

Run from `~/isaac/IsaacLab` with the existing project and uv environment:

```bash
ROOT="$HOME/isaac/g1_wind_sac_14dof"
SCRIPTS="$HOME/Downloads/G1script"
uv run --extra video --with-editable "$ROOT" --with "numpy>=2.0,<2.5" python "$SCRIPTS/g1_retention_campaign_76.py"
```

## Do not remove these external dependencies

- `~/g1_physical_aero_audit.zip`
- `ROOT/Shielding eval/g1_mesh_audit_20261130_113428_339661.zip`
- `ROOT/Shielding eval/g1_adaptive_gpu_wake.json` and `.npz`
- `ROOT/Shielding eval/g1_adaptive_surface_gpu.json` and `.npz`
- Original SAC 11500 and incumbent SAC 4254 checkpoints; retain all comparison checkpoints and the original training source.
- Current project Python sources and robot assets.

Verify active files: `sha256sum -c SOURCE_SHA256SUMS`. Original README and original manifest, older scripts, panel fixture, nested campaign directories and their original ZIPs are in `G1script_history_2026-12-03.zip`. Restore historical scripts to their original layout in a separate historical copy if needed. The original manifest covers the original directory, not this subset. Do not execute old source-patching scripts against the current project.

Cleanup verification: archive CRC, syntax, original manifest checks and pinned helper hashes. No live CUDA execution or verification of external files was performed. No training data or checkpoint was modified.

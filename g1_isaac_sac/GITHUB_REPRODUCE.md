# G1 SAC reproducibility submission

Original relative paths retained for hash checks and existing scripts. Checkpoint progression is indexed in `checkpoint_manifest.csv` under `runs/pure_sac/`. Checkpoint numbers are per-run, not global environment transitions. Parent references are detected from project text, not inferred from chronological order; consult original run configurations. Full training replay, optimizer state and replay-buffer completeness have not been certified.

The official data, ten matched videos and all three processors are in `experiments/`. Step 111 is a single fixed-initial-condition trial per wind speed; Step 115 demonstrated run-to-run variability. Hybrid results are experimental and not a promoted controller.

Use the original IsaacLab environment and the existing project README. For the Step111 evaluator, use `--root` pointing at this repository and `--prepared` pointing at the selected actor export in `Sim2Sim/`. Some older scripts use `~/Downloads/G1script`; pass `--scripts` where supported or update paths without changing hash-checked historical source. Installation and actual simulation in the staged tree still require validation.

Review `cleanup_warnings.txt`, `large_files.csv`, all third-party licenses, absolute paths and potential private information before publishing. The original local project is unchanged. Files >=50 MiB require review; use Git LFS or Releases for large artifacts, never blindly commit them. Do not delete the original based on this staging tool alone.

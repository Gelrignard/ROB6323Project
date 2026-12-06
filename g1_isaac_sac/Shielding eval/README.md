# G1 aerodynamic shielding evaluation — Step 66.1 ready

This cleaned folder preserves original research evidence and relative paths. No simulation, training code, checkpoints or numerical data were modified. The most recent completed experiment is the Step 65.4 256-environment v2 pilot. Step 66.1 is the next strict baseline; no completed baseline results were present in the supplied ZIP.

## Keep this folder at

`~/isaac/g1_wind_sac_14dof/Shielding eval/`

The current scripts live in `~/Downloads/G1script/`. The evaluator also needs the existing checkpoint, simulator source and `~/g1_physical_aero_audit.zip` outside this folder. They are not supplied by this cleaned archive.

## Retained runtime dependencies (do not delete)

- `g1_mesh_audit_20261130_113428_339661.zip`
- `g1_adaptive_surface_gpu.json`
- `g1_adaptive_surface_gpu.npz`
- `g1_adaptive_gpu_wake.json`
- `g1_adaptive_gpu_wake.npz`

All five SHA-256 values match the constants in the current strict evaluator / verified live-pilot metadata. The original aerodynamic reference dataset JSON/NPZ pair and physical captures are also retained for earlier audit workflows. NPZ and ZIP files are ignored by Git but must remain available locally.

## Cleanup

| Category | Files | Uncompressed MiB |
|---|---:|---:|
| Original supplied files | 515 | 543.80 |
| Kept in clean folder | 431 | 65.32 |
| Moved to offline diagnostics ZIP | 79 | 133.99 |
| Retained only in original backup | 5 | 344.50 |

All 94 experiment metadata files, 93 rollout CSVs, 93 summary CSVs and 93 summary JSONs remain at their original paths. The incomplete run remains identifiable; it must not be counted as a completed evaluation. Earlier 18/20/22 m/s sweep reports and failed pilot JSON reports are retained. Distinct runs are not deduplicated merely because their metadata is identical.

Raw live-pilot NPZs (including the orphaned first 64-env attempt) remain in your original `Shielding eval(2).zip` backup. Per-step CSVs, recordings, two large historical detailed audit JSONs and historical source ZIPs are in `Shielding_eval_offline_diagnostics.zip`. Restore selected files from these archives to their original paths when re-auditing. The previous cleanup README, ignore file and manifest are in the offline archive as historical records; do not overwrite the new housekeeping files when restoring. Empty output directories are not included. The strict evaluator creates its own output directory.

`CLEANUP_MANIFEST.tsv` maps each original file to its destination with SHA-256 and byte count. `RUNTIME_SHA256SUMS` verifies the retained required inputs and reference dataset pair. From inside this folder run `sha256sum -c RUNTIME_SHA256SUMS`.

## GitHub upload

The local folder is not a public-release redaction. Original JSON/CSV metadata may contain local usernames, absolute paths, and machine details. Review these before publishing publicly; no evidence was silently redacted. Check upstream mesh redistribution terms and do not force-add binary assets without permission. The ignore file excludes NPZ, ZIP, MP4, per-step logs and the two large detailed audit reports if restored. Existing tracked files are not automatically untracked by ignore rules. About 43.39 MiB of original retained files are not excluded by the ignore patterns.

From the existing repository root:

```bash
git status --short -- "Shielding eval"
git add --dry-run -- "Shielding eval"
```

Keep the original supplied ZIP and the offline diagnostics archive outside the repository. The original ZIP is essential for re-auditing the five raw live-pilot NPZs. Do not delete other existing project files or data not represented in the supplied ZIP. Numerical agreement with the aerodynamic reference is not physical calibration or approval for training.

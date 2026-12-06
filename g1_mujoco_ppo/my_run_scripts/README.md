# my_run_scripts: the author's own launch scripts (not needed to use this repo)

These are the shell and Python helpers I used to start the training runs and evaluations
on my own machine (Windows 11 + WSL2). They are kept only as a record of the exact
commands and settings behind each result.

They will **not** run as they are on another computer: they contain absolute paths from my PC
(`/mnt/c/Users/...`, `~/Humanoidinwind/runs_rl/...`), a virtual environment at `~/rl`, run folders
and checkpoints that are not in this repository, and some call code from the team repository
(`experiments/...`).

Use the commands in the top-level README.md instead. Useful records:

| Script | What it ran |
|---|---|
| `run_v5.sh`, `run_v6.sh`, `run_v7.sh` | Training stages v5 -> v7 (v7 = the shipped policy) |
| `run_v8.sh` | Rejected standing fine-tune (round 3) |
| `contract_full.sh`, `contract_v8.sh` | Shared-test (contract) evaluations |
| `sac_style.sh` | SAC-style fixed-speed test |
| `r3_videos.sh`, `gait_inspect.sh` | Presentation videos and gait inspection |

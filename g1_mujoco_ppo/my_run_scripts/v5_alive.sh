date +%H:%M:%S
R=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-stage2_v5_curriculum | tail -1)
ls -l --time-style=+%H:%M:%S $R/progress.jsonl ~/Humanoidinwind/runs_rl/wind/stage2_v5_curriculum.log
ls $R/checkpoints
ps -o pid,etime,time,stat,cmd -p $(pgrep -f "name stage2_v5" | head -1) | cut -c1-90
nvidia-smi --query-compute-apps=pid,used_memory --format=csv

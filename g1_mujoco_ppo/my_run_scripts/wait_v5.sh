# usage: wait_v5.sh <min_step>  -> returns when an evaluation at >= min_step exists (or the run stopped)
R=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-stage2_v5_curriculum | tail -1)
until python3 -c "
import json,sys
L=[json.loads(x) for x in open('$R/progress.jsonl')]
sys.exit(0 if any('eval/avg_episode_length' in m and m['step']>=$1 for m in L) else 1)"; do
  pgrep -f "name stage2_v5" > /dev/null || { echo "run not running"; break; }
  sleep 30
done
bash /mnt/c/Users/Owner/Humanoidinwind/rl/wsl/v5_status.sh
ls $R/checkpoints 2>/dev/null

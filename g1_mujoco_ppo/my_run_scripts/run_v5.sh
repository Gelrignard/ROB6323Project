# v5: stand-still episodes, survival curriculum, near-goal turning, chatter penalty; warm start from v4 (20M).
source ~/rl/bin/activate
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
LOG=~/Humanoidinwind/runs_rl/wind/stage2_v5_curriculum.log
CK=~/Humanoidinwind/runs_rl/wind/20261121-141429-stage1_v4_warm/checkpoints/000020070400
setsid nohup python train_wind.py --name stage2_v5_curriculum --timesteps 250000000 --evals 13 --lr 1e-4 \
  --restore $CK > $LOG 2>&1 < /dev/null &
sleep 10
# keep this WSL session (and so the VM) alive while the run lasts
while pgrep -f "name stage2_v5_curriculum" > /dev/null; do sleep 60; done
grep -v -E "warp|dot_search" $LOG | tail -5

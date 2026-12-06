# v6: v5 environment, domain randomisation limited to the plan's list; continue from v5 (41.8M).
source ~/rl/bin/activate
pkill -INT -f "name stage2_v5_curriculum"; sleep 15; pkill -TERM -f "name stage2_v5_curriculum"; sleep 5
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
LOG=~/Humanoidinwind/runs_rl/wind/stage2_v6_dr.log
R5=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-stage2_v5_curriculum | tail -1)
CK=$R5/checkpoints/000041779200
setsid nohup python train_wind.py --name stage2_v6_dr --timesteps 150000000 --evals 9 --lr 1e-4 --dr requested \
  --restore $CK > $LOG 2>&1 < /dev/null &
sleep 10
while pgrep -f "name stage2_v6_dr" > /dev/null; do sleep 60; done
grep -v -E "warp|dot_search" $LOG | tail -5

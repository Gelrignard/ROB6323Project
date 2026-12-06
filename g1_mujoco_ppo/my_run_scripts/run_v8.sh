# Round 3 / task 4: fine-tune PPO-final (v7 90M) with extra standing episodes in left gusts, low lr.
source ~/rl/bin/activate
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.75
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
LOG=~/Humanoidinwind/runs_rl/wind/stage3_v8_standleft.log
CK=~/Humanoidinwind/runs_rl/wind/20261203-153246-stage2_v7_segcurr/checkpoints/000090112000
setsid nohup python train_wind.py --name stage3_v8_standleft --timesteps 70000000 --evals 5 --lr 3e-5 \
  --dr requested --stand-prob 0.4 --stand-left-gusts --start-level 12.5 --restore $CK > $LOG 2>&1 < /dev/null &
sleep 10
while pgrep -f "name stage3_v8_standleft" > /dev/null; do sleep 60; done
grep -v -E "warp|dot_search" $LOG | tail -5

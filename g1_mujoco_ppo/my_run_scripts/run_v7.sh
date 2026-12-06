# v7: v6 + curriculum trials every 10 s of windy walking; continue from v6's latest checkpoint.
source ~/rl/bin/activate
pkill -INT -f "name stage2_v6_dr"; sleep 15; pkill -TERM -f "name stage2_v6_dr"; sleep 5
rsync -a /mnt/c/Users/Owner/Humanoidinwind/rl/ ~/Humanoidinwind/rl/
cd ~/Humanoidinwind/rl
LOG=~/Humanoidinwind/runs_rl/wind/stage2_v7_segcurr.log
R6=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-stage2_v6_dr | tail -1)
CK=$R6/checkpoints/$(ls $R6/checkpoints | grep -v json | tail -1)
echo "restore from $CK"
setsid nohup python train_wind.py --name stage2_v7_segcurr --timesteps 90000000 --evals 6 --lr 1e-4 --dr requested \
  --restore $CK > $LOG 2>&1 < /dev/null &
sleep 10
while pgrep -f "name stage2_v7_segcurr" > /dev/null; do sleep 60; done
grep -v -E "warp|dot_search" $LOG | tail -5

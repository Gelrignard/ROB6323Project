# DIAL-MPC max-wind task (10 m goal, 0.10 m disk, 65 s), seed 7, shielded vs surface drag, a few vortex scales.
cd ~/rob6323project
source ~/repo_venv/bin/activate
OUT=outputs/experiments/dial_mpc_shielded/seed7
mkdir -p $OUT
for drag in shielded surface; do for s in 0.5 0.75 1.0; do
  setsid nohup python -m mpc --cases tornado --duration 65 --wind-scale $s --seed 7 --goal-offset 10 0 \
    --drag-model $drag --output $OUT/${drag}_scale$s > $OUT/${drag}_scale$s.log 2>&1 < /dev/null &
done; done
sleep 20
while pgrep -f "drag-model (shielded|surface)" > /dev/null; do sleep 60; done
for f in $OUT/*.log; do echo "== $f"; tail -12 $f; done

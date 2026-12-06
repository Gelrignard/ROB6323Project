cd ~/rob6323project
ls g1_mujoco_ppo/runs g1_mujoco_ppo/report | head -20
sed -n 1,40p g1_mujoco_ppo/README.md
grep -n 'ROOT\|G1_DIR\|unitree_rl_gym' g1_mujoco_ppo/g1_wind/circle_unitree.py | head
grep -n 'CACHE' g1_mujoco_ppo/g1_wind/shield.py | head -3
grep -o 'joint name="[a-z_]*"' sim_env/models/unitree_g1/g1.xml | tr '\n' ' '; echo
grep -n 'ankle_roll_link\|class="foot\|foot' sim_env/models/unitree_g1/g1.xml | head -20
grep -n 'keyframe\|key name' sim_env/models/unitree_g1/g1.xml | head
ls experiments/dial_mpc

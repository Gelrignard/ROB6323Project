set -e
SRC=/mnt/c/Users/Owner/Humanoidinwind/rl
DST=~/rob6323project/g1_mujoco_ppo
tr -d '\r' < $SRC/g1_wind_goal.py | sed -e 's/^import wind_mjx$/from g1_wind import wind_mjx/' \
    -e 's#Wind      rl/wind_mjx.py#Wind      g1_wind/wind_mjx.py#' > $DST/g1_wind/g1_wind_goal_v7.py
tr -d '\r' < $SRC/train_wind.py | sed -e 's/^import g1_wind_goal as wg  # noqa: E402$/from g1_wind import g1_wind_goal_v7 as wg  # noqa: E402/' \
    > $DST/train_wind_v7.py
tr -d '\r' < $SRC/contract_eval.py | sed -e 's/^import g1_wind_goal as wg$/from g1_wind import g1_wind_goal_v7 as wg/' -e '/^import wind_mjx$/d' \
    > $DST/contract_eval.py
tr -d '\r' < $SRC/dr_check.py | sed -e 's/^import g1_wind_goal as wg$/from g1_wind import g1_wind_goal_v7 as wg/' > $DST/dr_check.py
cd $DST
grep -n "g1_wind_goal\|import wind_mjx" g1_wind/g1_wind_goal_v7.py train_wind_v7.py contract_eval.py dr_check.py | head
source ~/rl/bin/activate
JAX_PLATFORMS=cpu python -c "
import sys; sys.argv=['x']
from g1_wind import g1_wind_goal_v7 as wg
import contract_eval, dr_check
print('imports ok', wg.default_config().wind.segment_steps)" 2>&1 | grep -v warp

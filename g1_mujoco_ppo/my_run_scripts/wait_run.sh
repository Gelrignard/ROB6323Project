# usage: wait_run.sh <run-name-suffix> <min_step>  -> returns at the first evaluation >= min_step (or if the run stops)
R=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-$1 | tail -1)
sleep 5
until [ -f $R/progress.jsonl ] && python3 -c "
import json,sys
L=[json.loads(x) for x in open('$R/progress.jsonl')]
sys.exit(0 if any('eval/avg_episode_length' in m and m['step']>=$2 for m in L) else 1)"; do
  pgrep -f "name $1" > /dev/null || { echo "run not running"; break; }
  sleep 30
done
source ~/rl/bin/activate
python3 - $R <<'EOF'
import json,sys
L=[json.loads(x) for x in open(sys.argv[1]+'/progress.jsonl')]
tr=[m for m in L if 'episode/success' in m]
for m in tr[::max(1,len(tr)//10)] + tr[-1:]:
    g=lambda k: m.get('episode/'+k, float('nan'))
    print(f"{m['step']/1e6:6.1f}M fall {g('fall'):.2f} goal {g('goal_success'):.2f} stand_ok {g('stand_ok'):.2f} level {g('level'):.1f} "
          f"wind {g('wind_mean'):.1f} gusts {g('gusts'):.2f} td_clean {g('td_rate_clean'):.2f} chatter {g('chatter'):.2f}")
for m in L:
    if 'eval/avg_episode_length' in m:
        g=lambda k: m.get('eval/episode_'+k, float('nan'))
        print(f"EVAL {m['step']/1e6:6.1f}M len {m['eval/avg_episode_length']*0.02:.1f}s fall {g('fall'):.2f} goal {g('goal_success'):.2f} "
              f"td_clean {g('td_rate_clean'):.2f} chatter {g('chatter'):.2f}")
EOF
ls $R/checkpoints 2>/dev/null | tr '\n' ' '

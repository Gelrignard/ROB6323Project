source ~/rl/bin/activate
R=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-stage2_v5_curriculum | tail -1)
pgrep -f "name stage2_v5" > /dev/null && echo "running" || echo "NOT running"
python3 - $R <<'EOF'
import json,sys
L=[json.loads(x) for x in open(sys.argv[1]+'/progress.jsonl')]
tr=[m for m in L if 'episode/success' in m]
for m in tr[::max(1,len(tr)//12)] + tr[-1:]:
    g=lambda k: m.get('episode/'+k, float('nan'))
    print(f"{m['step']/1e6:6.1f}M {m['wall_s']:6.0f}s fall {g('fall'):.2f} goal {g('goal_success'):.2f} stand_ok {g('stand_ok'):.2f} "
          f"level {g('level'):.1f} wind {g('wind_mean'):.1f} td {g('td_rate'):.2f} td_clean {g('td_rate_clean'):.2f} chatter {g('chatter'):.2f} gusts {g('gusts'):.2f}")
for m in L:
    if 'eval/avg_episode_length' in m:
        g=lambda k: m.get('eval/episode_'+k, float('nan'))
        print(f"EVAL {m['step']/1e6:6.1f}M len {m['eval/avg_episode_length']*0.02:.1f}s fall {g('fall'):.2f} goal {g('goal_success'):.2f} "
              f"td_clean {g('td_rate_clean'):.2f} chatter {g('chatter'):.2f}")
EOF

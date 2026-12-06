R=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-stage2_v7_segcurr | tail -n 1)
python3 - $R <<'EOF'
import json, sys
L = [json.loads(x) for x in open(sys.argv[1] + '/progress.jsonl')]
tr = [x for x in L if 'episode/level' in x]
for m in tr[-4:]:
    print(round(m['step'] / 1e6, 1), {k.split('/')[1]: round(v, 2) for k, v in m.items()
          if k.split('/')[-1] in ('fall', 'goal_success', 'level', 'wind_mean', 'gusts', 'td_rate_clean', 'chatter')})
for m in L:
    if 'eval/avg_episode_length' in m:
        g = lambda k: round(m.get('eval/episode_' + k, float('nan')), 2)
        print('EVAL', round(m['step'] / 1e6, 1), 'len', round(m['eval/avg_episode_length'] * 0.02, 1), 'fall', g('fall'),
              'goal', g('goal_success'), 'td', g('td_rate_clean'), 'chatter', g('chatter'))
EOF
ls $R/checkpoints | tr '\n' ' '

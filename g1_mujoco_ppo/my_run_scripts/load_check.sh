ps -eo pid,nlwp,pcpu,rss,cmd --sort=-pcpu | head -9 | cut -c1-120
grep -rn 'nthread\|ThreadPool\|cpu_count\|n_threads' ~/rob6323project/mpc/*.py | head -5
R=$(ls -d ~/Humanoidinwind/runs_rl/wind/*-stage2_v5_curriculum | tail -1)
tail -n 4 $R/progress.jsonl | python3 -c 'import sys,json
for l in sys.stdin:
    m=json.loads(l); print(round(m["step"]/1e6,1), round(m["wall_s"]))'
uptime

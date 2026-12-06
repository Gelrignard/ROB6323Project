#!/usr/bin/env bash
set -euo pipefail
ROOT="${ROOT:-$HOME/isaac/g1_wind_sac_14dof}"
PY="${PY:-$HOME/isaac/IsaacLab/.venv/bin/python}"
SCRIPT="$ROOT/G1script/g1_sac_ab_navigation_v2.py"
BASE="$ROOT/G1script/g1_sac_ab_navigation.py"
export MUJOCO_GL=egl
printf '%s  %s\n' e49837c19a670e391c81c9678228b2de3e3b5a86966ae5c50764f8d6a6a3821e "$BASE" 11cbf6382d38558753b257c9b09e7ae83e5485540eec67e956b61bab1fc5963c "$SCRIPT" | sha256sum -c -
[[ -x "$PY" ]] || { echo "Missing Python: $PY"; exit 1; }
if [[ -z "${PREP:-}" ]]; then
    mapfile -d '' -t candidates < <(find "$ROOT/Sim2Sim" -type f -name actor_step81.ts -print0)
    matches=()
    for actor in "${candidates[@]}"; do
        p="$(dirname "$actor")"
        [[ -f "$p/isaac_contract.json" && -f "$p/actor_export.json" && -f "$p/mujoco_model.json" && -f "$p/actor_test_vectors.npz" ]] || continue
        [[ $(sha256sum "$actor" | cut -d' ' -f1) == be828c08bbc8ada73a59590637477fdd09350d306fb90b918584c0b1d4cf8995 ]] && matches+=("$p")
    done
    if [[ ${#matches[@]} -ne 1 ]]; then
        printf 'Expected exactly one matching prepared directory; found %s\n' "${#matches[@]}"
        printf '%s\n' "${matches[@]}"
        echo 'Set PREP=/exact/prepared/directory and rerun.'; exit 1
    fi
    PREP="${matches[0]}"
fi
printf '%s  %s\n' be828c08bbc8ada73a59590637477fdd09350d306fb90b918584c0b1d4cf8995 "$PREP/actor_step81.ts" | sha256sum -c -
OUT="$ROOT/Sim2Sim/SAC_AB_multiseed_$(date +%Y%m%d_%H%M%S)"
mkdir "$OUT"
cp "$SCRIPT" "$OUT/"
cp "$0" "$OUT/run_sac_ab_multiseed.sh"
COMMON=(--root "$ROOT" --prepared "$PREP" --no-obstacles --distance 8 --speed .5 --seconds 40 --wind-period 3 --friction .6 --device cuda:0 --min-wind 8 --max-wind 25)
VIDEO=(); [[ "${RECORD_VIDEO:-0}" == 1 ]] || VIDEO=(--no-video)
for seed in 702 703 704 705 706; do
    for mode in baseline heading heading_brake; do
        name="${mode}_seed${seed}"
        "$PY" "$SCRIPT" "${COMMON[@]}" "${VIDEO[@]}" --seed "$seed" --nav-mode "$mode" --out "$OUT/$name" 2>&1 | tee "$OUT/$name.log"
    done
done
"$PY" - "$OUT" <<'PYIN'
import csv, json, hashlib, sys, zipfile
from pathlib import Path
out=Path(sys.argv[1]); rows=[]
for seed in range(702,707):
    for mode in ('baseline','heading','heading_brake'):
        p=out/f'{mode}_seed{seed}'
        r=json.loads((p/'result.json').read_text()); c=json.loads((p/'configuration.json').read_text())
        assert c['seed']==seed and c['navigation_mode']==mode
        rows.append(dict(seed=seed,mode=mode,success=r['success'],arrival_time_s=r['arrival_time_s'],fall_time_s=r['fall_time_s'],minimum_goal_distance_m=r['minimum_goal_distance_m'],final_goal_distance_m=r['final_goal_distance_m'],peak_reference_wind_mps=r['peak_reference_wind_mps'],runtime_error=r['runtime_error']))
with (out/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for mode in ('baseline','heading','heading_brake'):
    subset=[r for r in rows if r['mode']==mode]
    print(mode, sum(r['success'] for r in subset),'/',len(subset),'successes', 'runtime errors:',sum(r['runtime_error'] is not None for r in subset))
archive=Path.home()/'Downloads'/f'{out.name}_review.zip'
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.suffix in ('.json','.csv','.npz','.log','.py','.sh'): z.write(p,p.relative_to(out))
print('REVIEW:',archive);print('SHA256:',hashlib.sha256(archive.read_bytes()).hexdigest())
PYIN

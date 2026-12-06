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
OUT="$ROOT/Sim2Sim/SAC_AB_v2_$(date +%Y%m%d_%H%M%S)"
mkdir "$OUT"
COMMON=(--root "$ROOT" --prepared "$PREP" --no-obstacles --distance 8 --speed .5 --seconds 40 --seed 701 --wind-period 3 --friction .6 --device cuda:0)
VIDEO=(); [[ "${RECORD_VIDEO:-0}" == 1 ]] || VIDEO=(--no-video)
for mode in heading heading_brake; do
    for case in calm random_wind; do
        if [[ $case == calm ]]; then WIND=(--min-wind 0 --max-wind 0); else WIND=(--min-wind 8 --max-wind 25); fi
        name="${mode}_${case}"
        "$PY" "$SCRIPT" "${COMMON[@]}" "${VIDEO[@]}" "${WIND[@]}" --nav-mode "$mode" --out "$OUT/$name" 2>&1 | tee "$OUT/$name.log"
    done
done
"$PY" - "$OUT" <<'PY'
import json,sys,csv,zipfile,hashlib
from pathlib import Path
out=Path(sys.argv[1]); results=[]
for p in sorted(out.glob('*/result.json')):
    r=json.loads(p.read_text());c=json.loads((p.parent/'configuration.json').read_text());results.append(dict(case=p.parent.name,mode=c['navigation_mode'],success=r['success'],arrival_time_s=r['arrival_time_s'],fall_time_s=r['fall_time_s'],minimum_goal_distance_m=r['minimum_goal_distance_m'],final_goal_distance_m=r['final_goal_distance_m'],peak_reference_wind_mps=r['peak_reference_wind_mps'],runtime_error=r['runtime_error']))
assert len(results)==4
with (out/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
print(json.dumps(results,indent=2))
archive=Path.home()/'Downloads'/f'{out.name}_review.zip'
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.suffix in ('.json','.csv','.npz','.log'):z.write(p,p.relative_to(out))
print('REVIEW:',archive);print('SHA256:',hashlib.sha256(archive.read_bytes()).hexdigest())
PY

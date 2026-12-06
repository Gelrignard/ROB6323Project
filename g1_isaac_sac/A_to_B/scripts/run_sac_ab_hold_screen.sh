#!/usr/bin/env bash
set -euo pipefail
ROOT="${ROOT:-$HOME/isaac/g1_wind_sac_14dof}"
PY="${PY:-$HOME/isaac/IsaacLab/.venv/bin/python}"
PARENT="$ROOT/G1script/g1_sac_ab_navigation_v2.py"
SCRIPT="$ROOT/G1script/g1_sac_ab_hold_screen.py"
BASE="$ROOT/G1script/g1_sac_ab_navigation.py"
export MUJOCO_GL=egl
printf '%s  %s\n' e49837c19a670e391c81c9678228b2de3e3b5a86966ae5c50764f8d6a6a3821e "$BASE" 11cbf6382d38558753b257c9b09e7ae83e5485540eec67e956b61bab1fc5963c "$PARENT" f5c6696c31e5f4a11dcddeb48ef11d1e899e528949f61ef3dca141f397af36c2 "$SCRIPT" | sha256sum -c -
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
OUT="$ROOT/Sim2Sim/SAC_AB_hold_screen_$(date +%Y%m%d_%H%M%S)"
mkdir "$OUT"
cp "$SCRIPT" "$PARENT" "$0" "$OUT/"
COMMON=(--root "$ROOT" --prepared "$PREP" --no-obstacles --distance 8 --speed .5 --seconds 40 --wind-period 3 --friction .6 --device cuda:0 --nav-mode heading_brake)
VIDEO=(); [[ "${RECORD_VIDEO:-0}" == 1 ]] || VIDEO=(--no-video)
run_case() {
    local name="$1" seed="$2" low="$3" high="$4"
    if ! "$PY" "$SCRIPT" "${COMMON[@]}" "${VIDEO[@]}" --seed "$seed" --min-wind "$low" --max-wind "$high" --out "$OUT/$name" 2>&1 | tee "$OUT/$name.log"; then
        echo "Runtime/process failure: $name" | tee -a "$OUT/failures.log"
    fi
}
run_case calm_seed701 701 0 0
run_case wind_seed701 701 8 25
run_case wind_seed702 702 8 25
run_case wind_seed705 705 8 25
"$PY" - "$OUT" <<'PYIN'
import csv,json,sys,zipfile
from pathlib import Path
out=Path(sys.argv[1]); rows=[]
for name in ('calm_seed701','wind_seed701','wind_seed702','wind_seed705'):
    f=out/name/'result.json'
    r=json.loads(f.read_text()) if f.exists() else {'runtime_error':'missing result'}
    keys=('first_entry_s','success','fall_time_s','post_entry_complete','post_entry_max_goal_distance_m','post_entry_outside_steps','final_planar_speed_mps','terminal_hold_s','hold_pass','runtime_error')
    rows.append(dict(case=name,**{k:r.get(k) for k in keys}))
with (out/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for r in rows:print(r)
archive=Path.home()/'Downloads'/f'{out.name}_review.zip'
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.suffix in ('.json','.csv','.npz','.log','.py','.sh'):z.write(p,p.relative_to(out))
print('REVIEW:',archive)
PYIN

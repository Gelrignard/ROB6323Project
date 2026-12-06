#!/usr/bin/env python3
"""Step116: fixed-state GPU aerodynamic repeatability probe, no locomotion."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

EXPECTED = "cada575f10679711dc6715166ecd54008ee1b94e7170de209f02ea3bfc2ae75a"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def stats(a):
    a = np.asarray(a)
    if not np.isfinite(a).all():
        raise RuntimeError("nonfinite aerodynamic output")
    delta = a.astype(np.float64) - a[0].astype(np.float64)
    return dict(repeats=len(a), bitwise_equal_to_first=int(sum(
        np.array_equal(v.view(np.uint8), a[0].view(np.uint8)) for v in a)),
        max_abs_difference=float(np.max(np.abs(delta))),
        max_component_range=float(np.max(np.ptp(a.astype(np.float64), axis=0))),
        max_net_vector_difference=float(np.max(np.linalg.norm(delta.sum(axis=1), axis=1))),
        mean_net_vector=a.astype(np.float64).sum(axis=1).mean(axis=0).tolist())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--prepared",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--repeats",type=int,default=32)
    ap.add_argument("--max-wind",type=float,default=30.)
    a=ap.parse_args()
    if a.repeats<2 or a.out.exists():
        raise ValueError("need at least two repetitions and a new output directory")
    base=a.root/"G1script/g1_step111_crosswind_experiment.py"
    if sha(base)!=EXPECTED:
        raise RuntimeError("Step111 source hash mismatch")
    spec=importlib.util.spec_from_file_location("step111_probe_base",base)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    original=mod.create_aero
    report={}
    arrays={}
    def create(*args,**kwargs):
        pipe, hashes=original(*args,**kwargs)
        prepare,pressure=pipe.prepare,pipe.pressure
        def probe(state):
            # All calls use the same reset state and same pressure sample budget.
            st=prepare(state)
            full=a.max_wind<=2.
            for mode in ("fixed_prepared","fresh_prepare"):
                fs,ms=[],[]
                for i in range(a.repeats):
                    if mode=="fresh_prepare":
                        st=prepare(state)
                    f,m=pressure(st,full=full)
                    fs.append(f[0].detach().cpu().numpy().copy())
                    ms.append(m[0].detach().cpu().numpy().copy())
                F,M=np.stack(fs),np.stack(ms)
                arrays[mode+"_force"]=F
                arrays[mode+"_moment"]=M
                report[mode]={"force_N":stats(F),"COM_moment_Nm":stats(M)}
            report["aero_hashes"]=hashes
            return prepare(state)
        pipe.prepare=probe
        return pipe,hashes
    mod.create_aero=create
    # Exact original initial state, then stop before the simulation loop.
    sys.argv=[str(base),"--root",str(a.root),"--prepared",str(a.prepared),
        "--seconds","10","--seed","7","--heading","90","--max-wind",str(a.max_wind),
        "--no-video","--dry-run","--out",str(a.out)]
    mod.main()
    if not arrays: raise RuntimeError("probe not executed")
    a.out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(a.out/"fixed_state_wrenches.npz",**arrays)
    report.update(source_sha256=EXPECTED,wind_mps=a.max_wind,repeats=a.repeats,
        note="Fixed initial state, native pressure budget; COM moments are per-body, not ground-referenced.")
    (a.out/"repeatability.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    print("RESULTS:",a.out)

if __name__=="__main__":
    main()

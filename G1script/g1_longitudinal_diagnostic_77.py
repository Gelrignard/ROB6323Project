#!/usr/bin/env python3
"""Step 77: reuse Step 76 telemetry; at most one matched PI gain screen.
No training, no project changes, no increase in command bounds, no promotion.
"""
import argparse, csv, fcntl, hashlib, importlib.util, json, os, signal, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
WORKER_SHA='cdd59f26aeb31a174ff23ab586d764071eeb3f5d459923b1477b5fb5eae70fbb'
CKPT='runs/pure_sac/wind/20261203_142615_574867/sac_4096.pt'
CKPT_SHA='120a51bc749b0fc5c0ae481ed69a43c60fa07ce2bbb985c069814bc75461f840'
BASE_JSON_SHA='944bda220205d33fa8269528501abea10d140dd76445104c310a5b7584b8775a'
BASE_NPZ_SHA='21b732196642d9ede618e8d3d2ca7ee95dde7aa8d41dcc55b26b66dc61cec4e2'
INIT_HASH='981cefdf5ecea3fe9c0924f7ece6d7408248acc09490373cd2ea7e7b9b042a9f'
WIND_HASH='7dc6c043c10d6f51ef966bf25c8558002ad81c72084024f2087a6667b75b45ae'
BASE_REL='Shielding eval/Retention_76_v1/ret4096_full_s90_30-36_sinusoid_L1.35/result.json'

def digest(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def load_worker(p):
    require(digest(p)==WORKER_SHA,'Evaluator changed; restore pinned 74.3 evaluator.')
    spec=importlib.util.spec_from_file_location('g1_worker_77',p)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    m.POLICIES['ret4096']=(CKPT,CKPT_SHA);m.GAINS['strong']=(.75,.5)
    return m

def diagnose(a,rollouts):
    # The worker logs command/reference before each action and position after step.
    # Use first episodes only, world X displacement, not body-frame speed.
    pos=a['control_root_pos_local_m'].astype(np.float64)
    start=a['initial_root_pos_local_m'].astype(np.float64)
    vx=np.diff(np.concatenate((start[None],pos),axis=0),axis=0)[...,0]/.02
    ref=a['control_pi_reference_vx']; active=a['control_pi_active'].astype(bool)
    sat=a['control_pi_saturated'].astype(bool);act=a['control_action']; cmd=a['control_command_used']
    require(ref.shape==active.shape==sat.shape==vx.shape==(1000,64),'Unexpected telemetry shapes')
    require(cmd.shape==(1000,64,3) and act.shape==(1000,64,14),'Unexpected action/command shape')
    require(np.isfinite(ref).all() and np.isfinite(vx).all() and np.isfinite(cmd).all(),'Nonfinite telemetry')
    require(np.min(ref)>=.249999 and np.max(ref)<=.750001,'PI reference outside pinned bounds')
    rows=[]
    for r in rollouts:
        i=r['env_id']; n=r['steps']; v=vx[:n,i]; u=ref[:n,i]; ac=active[:n,i]; s=sat[:n,i]
        last=slice(max(0,n-250),n); low=u<=.255; high=u>=.745
        frac=lambda mask: float(np.mean(mask))
        # Saturation flag is the requested PI correction, not the actual slew-limited output.
        rows.append(dict(env_id=i,wind_reference_mps=r['wind_reference_mps'],heading_deg=r['heading_deg'],gust_fraction=r['gust_fraction'],strict_success=r['strict_success'],fall=r['fall'],crossing_steps=r['crossing_steps'],progress_m=r['net_forward_m'],mean_world_vx=float(v.mean()),mean_pi_reference=float(u.mean()),active_fraction=frac(ac),saturated_active_fraction=float(np.sum(s&ac)/max(1,np.sum(ac))),last5_world_vx=float(v[last].mean()),last5_pi_reference=float(u[last].mean()),last5_lower_bound_fraction=frac(low[last]),last5_upper_bound_fraction=frac(high[last]),last5_pi_saturated_fraction=frac(s[last]),last5_overspeed_at_lower_bound_fraction=frac((low&(v>.6))[last]),last5_underspeed_at_upper_bound_fraction=frac((high&(v<.4))[last]),last5_body_command_x=float(cmd[last,i,0].mean()),normalized_action_near_limit_fraction=frac(np.abs(act[:n,i])>=.99)))
    groups=[]
    for speed,heading in sorted(set((r['wind_reference_mps'],r['heading_deg']) for r in rows)):
        rr=[r for r in rows if (r['wind_reference_mps'],r['heading_deg'])==(speed,heading)]
        groups.append(dict(speed=speed,heading=heading,n=len(rr),strict=sum(r['strict_success'] for r in rr),**{k:float(np.mean([r[k] for r in rr])) for k in ('progress_m','mean_world_vx','mean_pi_reference','saturated_active_fraction','last5_world_vx','last5_pi_reference','last5_lower_bound_fraction','last5_upper_bound_fraction','last5_pi_saturated_fraction','normalized_action_near_limit_fraction')}))
    tail=[r for r in rows if r['wind_reference_mps']==36 and r['heading_deg']==0]
    require(len(tail)==8,'Unexpected tailwind group')
    # Conservative screening heuristic: sustained boundary use plus residual speed error.
    # This is not a formal proof of controllability or physical actuator saturation.
    count=sum(r['strict_success']==0 and r['last5_lower_bound_fraction']>=.5 and r['last5_world_vx']>.6 for r in tail)
    return rows,groups,count

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--scripts',type=Path,default=Path.home()/'Downloads/G1script')
    p.add_argument('--diagnose-only',action='store_true')
    p.add_argument('--output',type=Path)
    a=p.parse_args();require(not sys.flags.optimize,'Do not disable audit assertions')
    root=a.root.resolve();scripts=a.scripts.resolve();worker=scripts/'g1_overnight_74_3.py';m=load_worker(worker)
    base=root/BASE_REL;ckpt=root/CKPT
    require(digest(base)==BASE_JSON_SHA and digest(base.with_suffix('.npz'))==BASE_NPZ_SHA,'Step 76 evidence missing or changed')
    require(digest(ckpt)==CKPT_SHA,'Step 76 checkpoint mismatch')
    out=(a.output or root/'Shielding eval'/'Longitudinal_77_v1').resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    report={'status':'running','source_sha256':digest(__file__),'worker_sha256':WORKER_SHA,'checkpoint_sha256':CKPT_SHA,'thresholds':{'tailwind_failed_rollouts_at_lower_bound':4,'last5_bound_fraction':.5,'near_lower_bound_mps':.255,'last5_world_speed_mps':.6},'promotion':'none'}
    paths=[]
    def save():m.atomic_json(out/'summary.json',report)
    def record(j,path,video):
        rec=m.audit_screen(path,j,WORKER_SHA,video)
        require((rec['initial_hash'],rec['wind_hash'])==(INIT_HASH,WIND_HASH),'Initial state/wind hash mismatch')
        d=json.loads(path.read_text())
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as arr:rows,groups,count=diagnose(arr,d['rollouts'])
        csvpath=out/(j.gain+'_pi_diagnostics.csv')
        with csvpath.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        paths.append((j.gain,path));rec.update(groups=groups,tailwind_bound_limited_count=count,diagnostic_csv_sha256=digest(csvpath))
        report[j.gain]=rec;save();return rec
    try:
        b=record(m.Job('ret4096','full',90,30,36,'sinusoid',1.35),base,True)
        print('Baseline strict:',b['strict'],'/64; tailwind boundary-limited:',b['tailwind_bound_limited_count'],'/8',flush=True)
        for g in b['groups']:print(json.dumps(g),flush=True)
        if b['tailwind_bound_limited_count']>=4:
            report['status']='command_authority_limited';print('Skip gain screen: sustained lower command bound with remaining overspeed.',flush=True)
        elif a.diagnose_only:
            report['status']='diagnosed_only'
        else:
            j=m.Job('ret4096','strong',90,30,36,'sinusoid',1.35);folder=out/j.key;folder.mkdir(exist_ok=True);path=folder/'result.json'
            if not path.exists():
                require(not path.with_suffix('.npz').exists(),'Incomplete result; choose another --output directory')
                cmd=[sys.executable,str(worker),'--worker','--root',str(root),'--scripts',str(scripts),'--checkpoint',str(ckpt),'--checkpoint-sha256',CKPT_SHA,'--seed','90','--wind-speeds','30','36','--wind-mode','sinusoid','--longitudinal-scale','1.35','--controller','cascade','--pi-kp','.75','--pi-ki','.5','--output',str(path)]
                print('Running one stronger PI screen; log:',folder/'run.log',flush=True)
                with (folder/'run.log').open('w') as f:
                    proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                    try:rc=proc.wait()
                    except KeyboardInterrupt:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                        raise
                require(rc==0,f'Worker exit {rc}; see {folder}/run.log')
            r=record(j,path,False)
            report['status']='candidate_for_independent_validation' if m.eligible(r) and r['full_gate'] else 'tracking_gate_failed'
            print('Stronger PI strict:',r['strict'],'/64; falls:',r['falls'],'crossings:',r['crossing'],flush=True)
    except KeyboardInterrupt:report['status']='interrupted'
    except Exception as e:report.update(status='error',error=repr(e));raise
    finally:
        save();archive=out/'G1_longitudinal_77_review.zip';tmp=archive.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            z.write(out/'summary.json','summary.json');z.write(__file__,'source/'+Path(__file__).name);z.write(worker,'source/'+worker.name)
            for gain,path in paths:
                for f in (path,path.with_name(path.stem+'_rollouts.csv'),path.with_name(path.stem+'_conditions.csv'),path.parent/'runtime_configuration.json',out/(gain+'_pi_diagnostics.csv')):
                    if f.is_file():z.write(f,gain+'/'+f.name)
            for f in out.glob('*/run.log'):z.write(f,'logs/'+str(f.relative_to(out)))
        os.replace(tmp,archive);lock.close();print('Status:',report['status'],'\nUpload:',archive,flush=True)
if __name__=='__main__':main()

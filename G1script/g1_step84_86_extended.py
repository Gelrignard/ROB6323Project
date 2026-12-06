#!/usr/bin/env python3
"""Provisional Steps 84–86: fixed-speed walking envelope, contact metrics, conditional standing.
Extended campaign: low-wind gait reference and matched walking PI-off diagnostics.
Not the PPO team's ramp protocol. No training, no project source edits, no promotion.
Run in IsaacLab .venv directly. Reuses hash-pinned Step 79 evaluator, generating an isolated worker.
"""
import argparse, csv, fcntl, hashlib, importlib.util, importlib.metadata as md, inspect, json, math, os, shutil, signal, statistics, subprocess, sys, time, zipfile
from pathlib import Path

SOURCE='g1_step79_pi_authority.py'
SOURCE_SHA='159870483faf57201b179262b5f179c4d11874f9d949d81376ef0b1c02b99a49'
CKPT='runs/pure_sac/wind/20261203_171241_885022/sac_4096.pt'
CKPT_SHA='42a6a885ad1c459939157a5ce076197ca9be46e6beaef9e198e7508ff47e42f5'
SEEDS=(201,202,203,204,205)
PAIRS=((20,28),(32,36),(38,40),(42,43))
WALK_PAIRS=PAIRS+((0,10),)
ABLATION_PAIRS=((32,36),(42,43))
VERSIONS={'numpy':'2.3.1','numba':'0.64.0','torch':'2.11.0+cu128','newton':'1.5.2','scipy':'1.17.0'}

def require(x,msg):
    if not x: raise RuntimeError(msg)

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def atomic(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)

def replace(s,old,new):
    require(s.count(old)==1,'Unexpected source anchor: '+old[:120]);return s.replace(old,new,1)

def build_worker(s):
    s=replace(s,"    p.add_argument('--output', type=Path, required=True)","    p.add_argument('--standing', action='store_true')\n    p.add_argument('--output', type=Path, required=True)")
    s=replace(s,"    a.wind_speeds = sorted(a.wind_speeds)","    a.wind_speeds = sorted(a.wind_speeds)\n    if a.standing and a.controller!='no_pi': p.error('Standing requires no_pi; path feedback disabled in standing mode')")
    s=replace(s,"    fixed_forward_command(cfg,.5); enable_straight_heading(cfg)","    fixed_forward_command(cfg,0. if a.standing else .5); enable_straight_heading(cfg)")
    s=replace(s,"    saved = torch.load(paths['candidate_checkpoint'],map_location='cpu',weights_only=True)","    scoring_settings['standing']=a.standing\n    saved = torch.load(paths['candidate_checkpoint'],map_location='cpu',weights_only=True)")
    s=replace(s,"        elif a.controller=='no_pi':\n            enable_path_tracking(env,.5)","        elif a.controller=='no_pi' and not a.standing:\n            enable_path_tracking(env,.5)")
    s=replace(s,"        forward=float(v[:,0].mean());rmse=float(np.sqrt(np.mean((v[:,0]-.5)**2+v[:,1]**2)))\n        world_rmse=float(np.sqrt(np.mean((wv[:,0]-.5)**2+wv[:,1]**2)))", "        target=0. if settings.get('standing',False) else .5\n        forward=float(v[:,0].mean());rmse=float(np.sqrt(np.mean((v[:,0]-target)**2+v[:,1]**2)))\n        world_rmse=float(np.sqrt(np.mean((wv[:,0]-target)**2+wv[:,1]**2)))")
    s=replace(s,"        rows.append(dict(env_id=i,wind_reference_mps=", "        if settings.get('standing',False):\n            drift=float(np.linalg.norm(pos[:,:2]-start[:2],axis=1).max())\n            strict=directional=bool(survived and drift<=.5 and rmse<=.25 and world_rmse<=.25 and height>=.65 and heading_err<=10 and cross==0)\n        rows.append(dict(env_id=i,wind_reference_mps=")
    s=replace(s,"        initial_state={}\n", "        initial_state={}\n        contact_error=None; contact_sensor=None; contact_ids=None\n        try:\n            contact_sensor=env.scene['contact_forces']\n            names=list(contact_sensor.body_names)\n            contact_ids=[names.index(n) for n in ('left_ankle_roll_link','right_ankle_roll_link')]\n            test=e.tensor(contact_sensor.data.net_forces_w)[:,contact_ids,:]\n            if tuple(test.shape)!=(a.num_envs,2,3): raise RuntimeError('Unexpected contact shape')\n        except Exception as exc:\n            contact_error=repr(exc);contact_sensor=None\n            print('[CONTACT UNAVAILABLE]',contact_error,flush=True)\n")
    s=replace(s,"        with torch.no_grad():\n            for k in range(a.steps):", "        contact_samples=[]\n        with torch.no_grad():\n            for k in range(a.steps):")
    s=replace(s,"                stats['falls']+=int(fall.sum());stats['timeouts']+=int(timeout.sum())", "                if contact_sensor is not None:\n                    try:\n                        cf=e.tensor(contact_sensor.data.net_forces_w)[:,contact_ids,:].detach().cpu().numpy().copy()\n                        if cf.shape!=(a.num_envs,2,3) or not np.isfinite(cf).all(): raise RuntimeError('Invalid contact sample')\n                        contact_samples.append(cf)\n                    except Exception as exc:\n                        contact_error=repr(exc);contact_sensor=None;contact_samples.clear()\n                        print('[CONTACT UNAVAILABLE]',contact_error,flush=True)\n                stats['falls']+=int(fall.sum());stats['timeouts']+=int(timeout.sum())")
    s=replace(s,"        arrays.update(initial_state)","        arrays.update(initial_state)\n        if len(contact_samples)==a.steps: arrays['control_foot_contact_force_world_n']=np.asarray(contact_samples)\n        result['contact_telemetry']=dict(available=len(contact_samples)==a.steps,error=contact_error,body_names=['left_ankle_roll_link','right_ankle_roll_link'],sample_hz=50,source='net contact force on foot links; ground-only not guaranteed')")
    s=replace(s,"        result['controller_note']='Frozen direct SAC; mode='+a.controller+'; mission target 0.5 m/s; heading/path used in training, PI evaluation-only.'", "        result['controller_note']='Standing: zero translation, native heading, no PI or lateral path' if a.standing else 'Walking: frozen SAC with cascade PI and path feedback.'")
    s=replace(s,"        result['note']='Step 79 experimental PI authority test; frozen SAC; extrapolation beyond training command range; no physical calibration or promotion.'", "        result['note']='Provisional Steps 84–86 fixed-speed evaluation; not shared PPO ramp protocol; no physical calibration or promotion.'")
    s=replace(s,"((cmd[m]<.25)|(cmd[m]>.75))","((cmd[m]<.15)|(cmd[m]>.80))")
    return s

def load_worker(p):
    spec=importlib.util.spec_from_file_location('_overnight_worker',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    m.POLICIES['step81']=(CKPT,CKPT_SHA);m.GAINS['walk']=(.75,.375)
    s=inspect.getsource(m.audit_screen)
    s=replace(s,'max_correction=.25,','max_correction=.35,');s=replace(s,'<=.250001','<=.350001')
    ns=dict(vars(m));exec(compile(s,'<84_86_raw_audit>','exec'),ns);return m,ns['audit_screen']

def gait(force,dt=.02):
    # Debounce both transitions for 2 consecutive samples (40 ms); first state is unknown.
    import numpy as np
    x=np.linalg.norm(force,axis=2);n=len(x)
    if n<3:return None
    counts=[];duties=[]
    for j in range(2):
        c=bool(x[0,j]>=20);run=0;td=0;on=int(c)
        for f in x[1:,j]:
            change=(f<=10 if c else f>=20)
            run=run+1 if change else 0
            if run>=2:
                c=not c;td+=int(c);run=0
            on+=int(c)
        counts.append(td);duties.append(on/n)
    return dict(touchdowns_left=counts[0],touchdowns_right=counts[1],touchdowns_total_per_s=sum(counts)/(n*dt),duty_left=duties[0],duty_right=duties[1],touchdown_rate_asymmetry=abs(counts[0]-counts[1])/max(sum(counts),1),gait_samples=n)

def extract(path,task,seed):
    import numpy as np
    d=json.loads(path.read_text()); rows=[]
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as raw:
        keys=('control_fall','control_timeout','control_wind_reference_world_mps','control_wind_torso_world_mps','control_wind_net_force_world_n','control_root_pos_local_m','initial_root_pos_local_m','control_foot_contact_force_world_n')
        a={k:raw[k] for k in keys if k in raw.files}
        for r in d['rollouts']:
            i=r['env_id'];n=r['steps']; end=n-1
            # terminal post-reset contact is not trusted; drop last sample for any fall or timeout.
            valid=n-int(bool(a['control_fall'][end,i] or a['control_timeout'][end,i]))
            w=np.linalg.norm(a['control_wind_reference_world_mps'][:n,i],axis=-1)
            t=np.linalg.norm(a['control_wind_torso_world_mps'][:n,i],axis=-1)
            f=np.linalg.norm(a['control_wind_net_force_world_n'][:n,i],axis=-1)
            pos=a['control_root_pos_local_m'][:n,i,:2]-a['initial_root_pos_local_m'][i,:2]
            rr=dict(task=task,seed=seed,**r,peak_reference_mps=float(w.max()),peak_torso_mps=float(t.max()),peak_force_n=float(f.max()),terminal_sample_reference_mps=float(w[-1]) if r['fall'] else None,terminal_sample_torso_mps=float(t[-1]) if r['fall'] else None,terminal_sample_force_n=float(f[-1]) if r['fall'] else None,last_preterminal_force_n=float(f[valid-1]) if r['fall'] and valid else None,last_preterminal_torso_mps=float(t[valid-1]) if r['fall'] and valid else None,max_planar_drift_m=float(np.linalg.norm(pos,axis=-1).max()))
            if 'control_foot_contact_force_world_n' in a and valid>=3:rr.update(gait(a['control_foot_contact_force_world_n'][:valid,i]))
            rows.append(rr)
    return rows

def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def summarize(rows):
    from collections import defaultdict
    groups=defaultdict(list);series=defaultdict(list)
    for r in rows:
        groups[(r['task'],r['wind_reference_mps'],r['heading_deg'],r['gust_fraction'])].append(r)
        if r['task']!='stand_qual':series[(r['task'],r['seed'],r['heading_deg'],r['gust_fraction'],r['replica'])].append(r)
    by=[];limits=[]
    for (task,s,h,g),rr in sorted(groups.items()):
        gg=[x for x in rr if 'touchdowns_total_per_s' in x and x['survived_horizon']]
        by.append(dict(task=task,reference_mps=s,heading_deg=h,gust_fraction=g,n=len(rr),seeds=len({x['seed'] for x in rr}),strict=sum(x['strict_success'] for x in rr),falls=sum(x['fall'] for x in rr),survived=sum(x['survived_horizon'] for x in rr),mean_world_rmse=statistics.mean(x['world_velocity_rmse_mps'] for x in rr),peak_torso_mps=max(x['peak_torso_mps'] for x in rr),peak_force_n=max(x['peak_force_n'] for x in rr),gait_survivor_n=len(gg),mean_touchdowns_per_s=statistics.mean(x['touchdowns_total_per_s'] for x in gg) if gg else None,mean_duty_left=statistics.mean(x['duty_left'] for x in gg) if gg else None,mean_duty_right=statistics.mean(x['duty_right'] for x in gg) if gg else None))
    for (task,seed,h,g,rep),rr in sorted(series.items()):
        pairs={'walk':WALK_PAIRS,'stand':PAIRS,'walk_no_pi':ABLATION_PAIRS}[task]
        expected=sorted(x for pair in pairs for x in pair)
        rr=sorted(rr,key=lambda r:r['wind_reference_mps']);speeds=[r['wind_reference_mps'] for r in rr]
        record=dict(task=task,seed=seed,heading_deg=h,gust_fraction=g,replica=rep,tested_speeds=';'.join(map(str,speeds)),complete_grid=speeds==expected)
        for label,failed in [('fall',lambda r:bool(r['fall'])),('functional',lambda r:not r['strict_success'])]:
            first=next((i for i,r in enumerate(rr) if failed(r)),None)
            record[label+'_first_failed_test_mps']=rr[first]['wind_reference_mps'] if first is not None else None
            record[label+'_preceding_test_mps']=rr[first-1]['wind_reference_mps'] if first is not None and first>0 else None
            record[label+'_status']='observed_first_test_failure' if first==0 else 'observed_grid_failure' if first is not None else 'no_failure_through_max_tested'
            record[label+'_nonmonotonic']=bool(first is not None and any(not failed(r) for r in rr[first+1:]))
        limits.append(record)
    return by,limits

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof');p.add_argument('--scripts',type=Path,default=Path.home()/'Downloads/G1script');p.add_argument('--output',type=Path);p.add_argument('--hours',type=float,default=9);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    require(not sys.flags.optimize,'Assertions required');require(math.isfinite(a.hours) and a.hours>0,'Invalid budget')
    root=a.root.resolve();scripts=a.scripts.resolve();source=scripts/SOURCE
    plan=dict(seeds=SEEDS,pairs=PAIRS,walking_pairs=WALK_PAIRS,ablation_pairs=ABLATION_PAIRS,priority='walking grid, low-wind gait reference, standing qualification and conditional sweep, matched PI-off',wind_mode='ou (includes steady and stochastic)',nominal_load_scale=1.,walking_screens=25,standing_qualification_screens=5,standing_sweep_max_screens=20,walking_no_pi_max_screens=10,max_screens=60,max_rollouts=3840,horizon_s=20,replicas_per_seed_condition=4,protocol='provisional fixed-speed grid; not shared ramp; no exact fall threshold; terminal telemetry may contain reset state, inspect last preterminal sample separately',standing_gate='all 0 m/s qualification rollouts strict, no falls/crossings; 10 m/s diagnostic only')
    if a.dry_run:print(json.dumps(plan,indent=2));return
    out=(a.output or root/'Shielding eval'/('Step84_86_extended_'+time.strftime('%Y%m%d_%H%M%S'))).resolve();out.mkdir(parents=True,exist_ok=False)
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(status='running',plan=plan,budget_hours=a.hours,records=[],promotion='None',standing_qualified=None);all_rows=[];deadline=time.monotonic()+a.hours*3600
    def save():
        atomic(out/'summary.json',state);write_csv(out/'all_rollouts.csv',all_rows);by,limits=summarize(all_rows);write_csv(out/'condition_summary.csv',by);write_csv(out/'grid_failure_limits.csv',limits)
    class BudgetStop(Exception):pass
    def launch(cmd,log):
        remaining=deadline-time.monotonic()
        if remaining<15*60:raise BudgetStop('Less than 15 minutes remaining; no new screen launched')
        with log.open('x') as f:
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:rc=proc.wait(timeout=remaining)
            except BaseException:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                raise
        require(rc==0,f'Worker failed ({rc}); see {log}')
    try:
        save();shutil.copy2(__file__,out/Path(__file__).name)
        require(sha(source)==SOURCE_SHA,'Step79 source hash mismatch');require(sha(root/CKPT)==CKPT_SHA,'Step81 checkpoint hash mismatch')
        import numpy, numba, torch
        versions={k:md.version(k) for k in VERSIONS};state['versions']=versions;require(versions==VERSIONS and torch.cuda.is_available(),'Core dependency/CUDA mismatch')
        (out/'dependencies.txt').write_text('\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in md.distributions() if d.metadata['Name']))+'\n')
        worker=out/'g1_84_86_worker.py';text=build_worker(source.read_text());compile(text,str(worker),'exec');worker.write_text(text);worker_sha=sha(worker);state['worker_sha256']=worker_sha
        m,audit=load_worker(worker)
        def run(task,seed,low,high):
            require(shutil.disk_usage(out).free>=5*2**30,'Less than 5 GiB free; preserve evidence')
            folder=out/f'{task}_s{seed}_{low}-{high}';folder.mkdir();path=folder/'result.json';stand=task in ('stand','stand_qual');gain='off' if stand or task=='walk_no_pi' else 'walk';kp,ki=m.GAINS[gain]
            cmd=[sys.executable,str(worker),'--worker','--root',str(root),'--scripts',str(scripts),'--checkpoint',str(root/CKPT),'--checkpoint-sha256',CKPT_SHA,'--seed',str(seed),'--wind-speeds',str(low),str(high),'--wind-mode','ou','--longitudinal-scale','1.0','--controller','no_pi' if gain=='off' else 'cascade','--pi-kp',str(kp),'--pi-ki',str(ki),'--batch-limit','32','--output',str(path)]
            if stand:cmd+=['--standing']
            state['active_job']=folder.name;save();print('RUN',folder.name,flush=True);start=time.monotonic();launch(cmd,folder/'run.log')
            job=m.Job('step81',gain,seed,low,high,'ou',1.);r=audit(path,job,worker_sha,require_video=False)
            d=json.loads(path.read_text());require(d['settings']['standing']==stand,'Wrong task mode')
            with numpy.load(path.with_suffix('.npz'),allow_pickle=False) as z:
                if stand:require(numpy.max(numpy.abs(z['control_command_used'][:,:,:2]))<1e-6,'Standing translation command not zero')
            rr=extract(path,task,seed);all_rows.extend(rr);r.update(task=task,folder=folder.name,wall_seconds=time.monotonic()-start,contact_telemetry=d['contact_telemetry'])
            if task=='walk_no_pi':
                reference=[v for v in state['records'] if v['task']=='walk' and (v['seed'],v['low'],v['high'])==(seed,low,high)]
                require(len(reference)==1,'Missing paired PI-on reference')
                ref=reference[0];r['matched_pi_reference']=ref['folder'];r['matched_pi_initial']=r['initial_hash']==ref['initial_hash'];r['matched_pi_wind']=r['wind_hash']==ref['wind_hash']
                r['matched_pi_comparison']=r['matched_pi_initial'] and r['matched_pi_wind']
                if not r['matched_pi_comparison']:print('[WARNING] PI comparison not matched; retain as unpaired evidence',folder.name,flush=True)
            state['records'].append(r);save();print('DONE',folder.name,'strict',r['strict'],'falls',r['falls'],flush=True)
        # Interleave seeds across speed pairs. All fixed-speed failures are valid data.
        for lo,hi in WALK_PAIRS:
            for seed in SEEDS:run('walk',seed,lo,hi)
        for seed in SEEDS:run('stand_qual',seed,0,10)
        calm=[r for r in all_rows if r['task']=='stand_qual' and r['wind_reference_mps']==0]
        state['standing_qualified']=len(calm)==160 and all(r['strict_success'] and not r['fall'] and not r['crossing_steps'] for r in calm);save()
        if state['standing_qualified']:
            for lo,hi in PAIRS:
                for seed in SEEDS:run('stand',seed,lo,hi)
        # Matched PI contribution, same checkpoint, seeds, wind pairs and nominal load.
        # No-PI retains lateral path and heading feedback. Locomotion failures are data.
        for lo,hi in ABLATION_PAIRS:
            for seed in SEEDS:run('walk_no_pi',seed,lo,hi)
        state['status']='complete' if state['standing_qualified'] else 'complete_standing_not_qualified'
    except BudgetStop as exc:state.update(status='budget_stop',error=str(exc))
    except subprocess.TimeoutExpired:state.update(status='budget_timeout',error='Active screen stopped at time budget; partial output retained')
    except KeyboardInterrupt:state['status']='interrupted'
    except BaseException as exc:state.update(status='error',error=repr(exc));raise
    finally:
        state['gait_available_screens']=sum(r['contact_telemetry']['available'] for r in state['records']);save()
        tmp=out/'review.tmp';archive=out/'G1_step84_86_extended_review.zip'
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file() and f.suffix in ('.json','.csv','.log','.txt','.py'):z.write(f,f.relative_to(out))
        os.replace(tmp,archive);lock.close();print('STATUS',state['status'],'REVIEW',archive,flush=True)

if __name__=='__main__':main()

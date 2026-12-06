#!/usr/bin/env python3
"""Step 94 isolated deterministic gust pulses. Frozen Step81, HD recording, no training. First episode only."""
import argparse,csv,hashlib,importlib.util,importlib.metadata as md,json,math,os,shutil,subprocess,sys,time,zipfile
from pathlib import Path
SOURCE='g1_step79_pi_authority.py'
SOURCE_SHA='159870483faf57201b179262b5f179c4d11874f9d949d81376ef0b1c02b99a49'
CKPT='runs/pure_sac/wind/20261203_171241_885022/sac_4096.pt'
CKPT_SHA='42a6a885ad1c459939157a5ce076197ca9be46e6beaef9e198e7508ff47e42f5'
STEPS=2500
N=32
SEEDS=(501,502,503,504)
VIDEO_HEADINGS={501:0.,502:90.,503:180.,504:270.}
PULSES=((5.,10.),(13.,20.),(21.,30.),(29.,36.),(37.,43.))
VERSIONS={"numpy":"2.3.1","numba":"0.64.0","torch":"2.11.0+cu128","newton":"1.5.2","scipy":"1.17.0"}

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def rep(s,a,b):
    require(s.count(a)==1,'Unexpected source anchor: '+a[:100]);return s.replace(a,b,1)
def atomic(p,data):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def write_csv(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

# The following is embedded in the generated worker and imported for independent postprocessing.
RAMP_CODE=r'''
FIRST_HEADING=0.
CAP_GUSTS=True

def nominal_trace(steps):
    import numpy as np
    return np.asarray([pulse_speed(k*.02) for k in range(steps)],dtype=np.float64)

PULSES=((5.,10.),(13.,20.),(21.,30.),(29.,36.),(37.,43.))
def pulse_speed(t):
    import math
    for start,peak in PULSES:
        d=t-start
        if 0<=d<.5:return peak*(1-math.cos(math.pi*d/.5))/2
        if .5<=d<2.5:return peak
        if 2.5<=d<3.:return peak*(1+math.cos(math.pi*(d-2.5)/.5))/2
    return 0.

def condition_table(speeds=(0.,43.)):
    headings=[FIRST_HEADING]+[h for h in (0.,90.,180.,270.) if h!=FIRST_HEADING]
    return [(43.,h,0.,r) for h in headings for r in range(8)]

def prescribed_trace(speeds,seed,steps=2500,mode='ou'):
    import numpy as np
    assert mode=='ou'
    q=np.asarray(condition_table(speeds)); theta=np.deg2rad(q[:,1]); direction=np.stack((np.cos(theta),np.sin(theta),np.zeros(len(q))),1)
    mean=nominal_trace(steps); out=mean[:,None,None]*direction[None,:,:]
    return out

def score_rollouts(a,settings,speeds=(0.,43.),wind_mode='ou',seed=401):
    import numpy as np
    q=a['conditions'];T,N=a['control_fall'].shape
    assert T==2500 and N==32 and np.array_equal(q,np.asarray(condition_table(speeds)))
    expected=prescribed_trace(speeds,seed,T,wind_mode)
    actual=a['control_wind_reference_world_mps']
    if np.max(np.abs(actual-expected))>2e-4:raise RuntimeError('Prescribed pulse wind telemetry mismatch')
    if CAP_GUSTS and np.linalg.norm(actual,axis=-1).max()>43.0002:raise RuntimeError('Reference cap exceeded')
    if not np.allclose(a['control_wind_target_mps'],nominal_trace(T)[:,None],rtol=0,atol=2e-4):raise RuntimeError('Pulse target telemetry mismatch')
    mean=nominal_trace(T);rows=[]
    for i,(_,heading,gust,replica) in enumerate(q):
        done=a['control_fall'][:,i]|a['control_timeout'][:,i];ends=np.flatnonzero(done);n=int(ends[0]+1) if len(ends) else T
        fall=bool(a['control_fall'][n-1,i]); timeout=bool(a['control_timeout'][n-1,i]);survived=n==T and not fall and not timeout
        # Avoid potentially auto-reset terminal pose/force/contact samples.
        valid=n-int(fall or timeout);last=valid-1
        wind=np.linalg.norm(actual[:n,i],axis=-1)
        pos=a['control_root_pos_local_m'][:valid,i].astype(np.float64);start=a['initial_root_pos_local_m'][i].astype(np.float64)
        v=a['control_root_lin_vel_b_mps'][:valid,i].astype(np.float64)
        yaw=a['control_root_yaw_rad'][:valid,i].astype(np.float64)
        wv=np.diff(np.vstack((start,pos)),axis=0)/.02
        progress,lateral=(pos[-1]-start)[:2] if valid else (0.,0.)
        forward=float(v[:,0].mean()) if valid else None
        rmse=float(np.sqrt(np.mean((v[:,0]-.5)**2+v[:,1]**2))) if valid else None
        wrmse=float(np.sqrt(np.mean((wv[:,0]-.5)**2+wv[:,1]**2))) if valid else None
        height=float(pos[:,2].mean()) if valid else None
        heading_err=float(np.rad2deg(np.mean(np.abs(np.arctan2(np.sin(yaw),np.cos(yaw)))))) if valid else None
        cross=int(np.sum((a['control_foot_separation_m'][:valid,i]<0)|(a['control_knee_separation_m'][:valid,i]<0)))
        strict=bool(survived and forward>=.4 and rmse<=.25 and wrmse<=.25 and height>=.65 and 20.-1e-6<=progress<=30.+1e-6 and abs(lateral)<=.5 and heading_err<=10 and cross==0)
        torso=np.linalg.norm(a['control_wind_torso_world_mps'][:valid,i],axis=-1);force=np.linalg.norm(a['control_wind_net_force_world_n'][:valid,i],axis=-1)
        rows.append(dict(env_id=i,heading_deg=float(heading),gust_fraction=float(gust),replica=int(replica),steps=n,valid_steps=valid,fall=int(fall),timeout=int(timeout),survived_horizon=int(survived),strict_success=int(strict),status='fall' if fall else 'unexpected_timeout' if timeout else 'right_censored_at_horizon',event_time_s=n*.02 if fall else None,nominal_wind_at_fall_mps=float(mean[n-1]) if fall else None,actual_reference_at_fall_mps=float(wind[-1]) if fall else None,last_preterminal_torso_mps=float(torso[-1]) if fall and valid else None,last_preterminal_force_n=float(force[-1]) if fall and valid else None,max_nominal_exposed_mps=float(mean[:n].max()),peak_reference_mps=float(wind.max()),peak_torso_wind_mps=float(torso.max()) if valid else None,peak_force_n=float(force.max()) if valid else None,net_forward_m=float(progress),final_lateral_m=float(lateral),mean_abs_heading_error_deg=heading_err,forward_mps=forward,rmse_mps=rmse,world_velocity_rmse_mps=wrmse,mean_pelvis_height_m=height,crossing_steps=cross))
    groups=[]
    for heading,gust in sorted(set(tuple(x[1:3]) for x in q)):
        rr=[r for r in rows if (r['heading_deg'],r['gust_fraction'])==(heading,gust)];nn=len(rr);strict=sum(r['strict_success'] for r in rr);surv=sum(r['survived_horizon'] for r in rr)
        groups.append(dict(heading_deg=float(heading),gust_fraction=float(gust),rollouts=nn,strict_successes=strict,survived=surv,falls=sum(r['fall'] for r in rr),crossing_steps=sum(r['crossing_steps'] for r in rr),condition_pass=bool(strict/nn>=.85 and surv/nn>=.95)))
    return rows,groups

'''

def build_worker(s):
    start=s.index('def condition_table(');end=s.index('def directional_scales(',start);s=s[:start]+RAMP_CODE+s[end:]
    s=rep(s,"choices=(64,), default=64","choices=(32,), default=32")
    s=rep(s,"choices=(1000,), default=1000","choices=(2500,), default=2500")
    s=rep(s,"default=[24.,26.]","default=[0.,43.]")
    s=rep(s,"    p.add_argument('--output', type=Path, required=True)","    p.add_argument('--first-heading',type=float,choices=(0.,90.,180.,270.),default=0.)\n    p.add_argument('--uncapped-gusts',action='store_true')\n    p.add_argument('--output', type=Path, required=True)")
    s=rep(s,"    a = p.parse_args()","    a = p.parse_args()\n    global FIRST_HEADING,CAP_GUSTS\n    FIRST_HEADING=a.first_heading;CAP_GUSTS=not a.uncapped_gusts\n    if sorted(a.wind_speeds)!=[0.,43.] or a.wind_mode!='ou':p.error('Ramp requires [0,43] and OU mode')")
    s=rep(s,"cfg.scene.num_envs=a.num_envs; cfg.seed=a.seed","cfg.scene.num_envs=a.num_envs; cfg.seed=a.seed; cfg.episode_length_s=52.")
    s=rep(s,"            self._wind_speed.copy_(self._fixed_speed)","            self._fixed_speed.fill_(pulse_speed(idx*.02))\n            self._wind_speed.copy_(self._fixed_speed)")
    s=rep(s,"                if (k+1)%100==0:print(f\"[PILOT] step={k+1} falls={stats['falls']} timeouts={stats['timeouts']} refreshes={stats['refreshes']} writes={stats['writes']}\",flush=True)","                if (k+1)%100==0:\n                    first=np.any(np.asarray([x['fall']|x['timeout'] for x in locomotion]),axis=0)\n                    by_direction=' '.join(f'{int(h)}deg:{sum(not first[i] for i,c in enumerate(env.conditions) if c[1]==h)}/8' for h in (0.,90.,180.,270.))\n                    print(f'[RAMP] step={k+1}/{a.steps} t={(k+1)*.02:.2f}s pulse={pulse_speed(k*.02):.2f}m/s first-episode active={int((~first).sum())}/{a.num_envs} | {by_direction}',flush=True)")
    s=rep(s,"int(bool(((env.wind_world.norm(dim=-1)-env._fixed_speed).abs()>1e-5).any()))","int(bool((env.wind_world.norm(dim=-1)>1e-5).any()))")
    s=s.replace('gust_nonzero_control_steps','pulse_nonzero_control_steps')
    s=rep(s,"wind_mps=float(speed),heading_deg=float(heading)","ramp_ceiling_mps=float(speed),heading_deg=float(heading)")
    s=rep(s,"((cmd[m]<.25)|(cmd[m]>.75))","((cmd[m]<.15)|(cmd[m]>.80))")
    s=rep(s,"result['note']='Step 79 experimental PI authority test; frozen SAC; extrapolation beyond training command range; no physical calibration or promotion.'","result['note']='Step 94: isolated deterministic gust pulses, first episode only. Frozen Step81, nominal loading, no physical calibration. Terminal pose/force excluded. Not a steady-wind failure threshold.';result['gust_pulses']=dict(schedule=PULSES,rise_s=.5,hold_s=2.,decay_s=.5,ceiling_mps=43.,cap_gusts=True,episode_horizon_s=50.)")
    # Only modify the generated worker's rendering setup, after the stock recorder config.
    s=rep(s,"        filename_prefix='adaptive_live')", "        filename_prefix='adaptive_live')\n        import g1_wind_sac_14.recording as recording_hd\n        recording_hd._CAMERA_EYE_OFFSET = (1.55, -2.00, 0.75)\n        recording_hd._CAMERA_TARGET_OFFSET = (0.0, 0.0, 0.12)\n        vis=cfg.sim.visualizer_cfgs[0]\n        vis.window_width=2560\n        vis.window_height=1440\n        vis.eye=(1.55,-2.00,1.52)\n        vis.lookat=(0.,0.,.89)\n        vis.focal_length=18.0\n        print('[HD] 2560x1440 native render; closer tracking camera',flush=True)")
    # Remove unused original campaign to avoid accidental execution or audit using old contract.
    s=s[:s.index('# --- Overnight orchestration')]+"\nif __name__=='__main__':\n    evaluator_main()\n"
    compile(s,'<ramp_worker>','exec');return s

def load_worker(p):
    spec=importlib.util.spec_from_file_location('_g1_ramp_worker',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m

def audit(path,m,seed,heading,uncapped):
    import numpy as np
    d=json.loads(path.read_text());zpath=path.with_suffix('.npz');require(sha(zpath)==d['npz_sha256'],'NPZ hash mismatch');require(d['evaluated_checkpoint_sha256']==CKPT_SHA,'Checkpoint mismatch');require(d['pilot_sha256']==sha(Path(m.__file__)),'Worker mismatch')
    require(d['pass_structural'] and d['live_numerical_pass'],'Numerical/structural gate failed')
    require(d['counts']['refreshes']==d['counts']['writes']==STEPS*10,'Physics schedule mismatch')
    expected_count=(5+len(range(100,STEPS,100)))*10*N
    require(d['reference_count']==d['reference_pass_count']==expected_count,'Reference count mismatch')
    m.FIRST_HEADING=heading;m.CAP_GUSTS=not uncapped
    with np.load(zpath,allow_pickle=False) as a:
        rows,groups=m.score_rollouts(a,d['scoring_settings'],[0.,43.],'ou',seed)
        require(rows==d['rollouts'] and groups==d['conditions'],'Scoring mismatch')
        require(not any(r['timeout'] for r in rows),'Unexpected early timeout; not a fall')
        P,C,O=a['P'],a['C'],a['O'];F,M=a['candidate'][...,:3],a['candidate'][...,3:];f,mom=a['reference'][...,:3],a['reference'][...,3:];ground=P[:,:,0].copy();ground[:,:,2]=O[:,:,2];arm=C-ground[:,:,None];df,dm=F-f,M-mom;dg=dm+np.cross(arm,df);mg=mom+np.cross(arm,f)
        norm=lambda x:np.linalg.norm(x.reshape(x.shape[0],x.shape[1],-1),axis=-1)
        ab=np.stack((norm(df.sum(2)),norm(dg.sum(2)),norm(df),norm(dm)),axis=-1);den=np.stack((norm(f.sum(2)),norm(mg.sum(2)),norm(f),norm(mom)),axis=-1);rel=ab/np.maximum(den,1e-12)
        require(rel.shape==(expected_count//N,N,4) and np.max(rel)<=.05 and np.allclose(rel,a['relative'],rtol=1e-12,atol=1e-12),'Independent aerodynamic audit failed')
        require(np.max(np.abs(a['control_action']))<=1.000001 and np.max(np.abs(a['control_pi_reference_vx']-.5))<=.350001,'Action/PI contract mismatch')
        traces=[];pulse_rows=[]
        for r in rows:
            i=r['env_id'];n=r['valid_steps'];prev=a['initial_root_pos_local_m'][i];p=a['control_root_pos_local_m'][:n,i];v=np.diff(np.vstack((prev,p)),axis=0)/.02
            for j,(start,peak) in enumerate(PULSES):
                stop=start+3.; next_start=PULSES[j+1][0] if j+1<len(PULSES) else 50.
                b,e,c=round(start/.02),round(stop/.02),round(next_start/.02)
                valid_end=min(e,n); recovery_end=min(c,n)
                survived_pulse=bool(n>=e and not (r['fall'] and r['steps']<=e))
                survived_recovery=bool(n>=c and not (r['fall'] and r['steps']<=c))
                a_force=a['control_wind_net_force_world_n'][b:valid_end,i]
                rec_v=v[max(e,c-50):recovery_end]
                pulse_rows.append(dict(seed=seed,env_id=i,heading_deg=r['heading_deg'],pulse_peak_reference_mps=peak,pulse_start_s=start,pulse_end_s=stop,recovery_end_s=next_start,entered_pulse=int(n>b),survived_pulse=int(survived_pulse),survived_through_recovery=int(survived_recovery),peak_force_n=float(np.linalg.norm(a_force,axis=-1).max()) if len(a_force) else None,final_recovery_1s_velocity_rmse_mps=float(np.sqrt(np.mean((rec_v[:,0]-.5)**2+rec_v[:,1]**2))) if survived_recovery and len(rec_v)==50 else None))
            # 10 Hz telemetry; terminal event retained in rollouts.csv separately.
            for k in sorted(set(range(0,n,5))|({n-1} if n else set())):
                U=a['control_wind_reference_world_mps'][k,i];t=a['control_wind_torso_world_mps'][k,i];Fnet=a['control_wind_net_force_world_n'][k,i]
                traces.append(dict(seed=seed,env_id=i,heading_deg=r['heading_deg'],gust_fraction=r['gust_fraction'],replica=r['replica'],state_time_s=(k+1)*.02,wind_sample_time_s=k*.02,nominal_reference_mps=float(m.pulse_speed(k*.02)),wind_reference_x_mps=float(U[0]),wind_reference_y_mps=float(U[1]),wind_reference_mps=float(np.linalg.norm(U)),torso_wind_mps=float(np.linalg.norm(t)),net_force_n=float(np.linalg.norm(Fnet)),world_forward_mps=float(v[k,0]),world_lateral_mps=float(v[k,1]),forward_m=float(p[k,0]-prev[0]),lateral_m=float(p[k,1]-prev[1]),pelvis_height_m=float(p[k,2]),yaw_deg=float(np.rad2deg(a['control_root_yaw_rad'][k,i])),lean_deg=float(np.linalg.norm(a['control_lean_deg'][k,i])),pi_reference_mps=float(a['control_pi_reference_vx'][k,i]),pi_saturated=int(a['control_pi_saturated'][k,i])))
    write_csv(path.parent/'telemetry_10hz.csv',traces)
    write_csv(path.parent/'pulse_recovery.csv',pulse_rows)
    return [dict(seed=seed,**r) for r in rows],dict(seed=seed,reference_count=expected_count,max_error=float(rel.max()),json_sha=sha(path),npz_sha=sha(zpath),mean_control_ms=d['mean_control_ms'])

def summarize(rows):
    import statistics
    groups=[];curve=[]
    for h in (0.,90.,180.,270.):
        for g in (0.,.15):
            rr=[r for r in rows if r['heading_deg']==h and r['gust_fraction']==g]
            if not rr:continue
            f=[r for r in rr if r['fall']];c=[r for r in rr if r['survived_horizon']]
            groups.append(dict(heading_deg=h,gust_fraction=g,rollouts=len(rr),seeds=len({r['seed'] for r in rr}),falls=len(f),survived=len(c),strict=sum(r['strict_success'] for r in rr),observed_fall_mean_nominal_mps=statistics.mean(r['nominal_wind_at_fall_mps'] for r in f) if f else None,observed_fall_mean_reference_mps=statistics.mean(r['actual_reference_at_fall_mps'] for r in f) if f else None,censored=len(c),peak_torso_mps=max((r['peak_torso_wind_mps'] for r in rr if r['peak_torso_wind_mps'] is not None),default=None)))
            for j,(start,peak) in enumerate(PULSES):
                stop=PULSES[j+1][0] if j+1<len(PULSES) else 50.
                k=round(stop/.02);alive=sum(r['valid_steps']>=k for r in rr)
                curve.append(dict(heading_deg=h,gust_fraction=g,pulse_peak_reference_mps=peak,recovery_end_s=stop,rollouts=len(rr),surviving_through_recovery=alive,survival_fraction=alive/len(rr)))
    return groups,curve

def plot(out,rows,curve):
    try:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib unavailable; CSVs retained',flush=True);return
    fig,ax=plt.subplots(figsize=(10,5.5))
    for h in (0.,90.,180.,270.):
        for g in (0.,.15):
            r=[x for x in curve if x['heading_deg']==h and x['gust_fraction']==g]
            if r:ax.step([x['pulse_peak_reference_mps'] for x in r],[100*x['survival_fraction'] for x in r],where='post',label=f'{int(h)} deg',linestyle='--' if g else '-')
    ax.set(xlabel='Pulse peak reference wind (m/s at 10 m)',ylabel='Survival through recovery (%)',ylim=(0,103),title='Isolated gust rejection: cumulative survival');ax.grid(alpha=.25);ax.legend(ncol=2);fig.tight_layout();fig.savefig(out/'pulse_survival.png',dpi=160);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof');p.add_argument('--scripts',type=Path);p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--uncapped-gusts',action='store_true');p.add_argument('--no-video',action='store_true');p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    require(len(set(a.seeds))==len(a.seeds) and all(s in VIDEO_HEADINGS for s in a.seeds) and not a.uncapped_gusts,'Invalid seeds');root=a.root.resolve();scripts=(a.scripts or root/'G1script').resolve();source=scripts/SOURCE
    plan=dict(seeds=a.seeds,rollouts=N*len(a.seeds),duration_s=50,envs=N,steps=STEPS,replicas_per_seed_condition=8,video_headings_deg={str(seed):VIDEO_HEADINGS[seed] for seed in a.seeds},pulse_schedule=PULSES,nominal_cap_mps=43,instantaneous_cap=not a.uncapped_gusts,wind_mode='isolated deterministic gust pulses; OU code path used only for prescribed trace',controller='cascade',kp=.75,ki=.375,pi_limit=.35,checkpoint=CKPT,checkpoint_sha=CKPT_SHA,source_sha=SOURCE_SHA,video=not a.no_video, purpose='HD transient gust experiment; no training', camera=dict(width=2560,height=1440,eye_offset=[1.55,-2.,.75],target_offset=[0.,0.,.12],focal_length=18.))
    if a.dry_run:
        require(sha(source)==SOURCE_SHA,'Original evaluator changed');build_worker(source.read_text());print(json.dumps(plan,indent=2));return
    require(sha(source)==SOURCE_SHA,'Original evaluator changed');ckpt=root/CKPT;require(sha(ckpt)==CKPT_SHA,'Final checkpoint changed');physical=root/'Research_evidence/g1_physical_aero_audit.zip';require(physical.is_file(),'Missing consolidated physical archive: '+str(physical))
    out=root/'Shielding eval'/('Step94_Gust_only_HD_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False);worker=out/'g1_ramp_worker.py';worker.write_text(build_worker(source.read_text()));shutil.copy2(__file__,out/'campaign.py');m=load_worker(worker)
    state=dict(status='running',plan=plan,records=[],worker_sha=sha(worker));rows=[];start=time.monotonic()
    def save():
        atomic(out/'summary.json',state);write_csv(out/'all_rollouts.csv',rows);g,c=summarize(rows);write_csv(out/'direction_summary.csv',g);write_csv(out/'survival_by_pulse.csv',c)
    def bundle():
        dest=root/'Research_evidence'/('G1_step94_gust_only_review_'+out.name.rsplit('_',2)[-2]+'_'+out.name.rsplit('_',1)[-1]+'.zip');dest.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file() and f.suffix in ('.py','.json','.csv','.log','.png','.txt') and '__pycache__' not in f.parts:z.write(f,f.relative_to(out))
        print('REVIEW ZIP:',dest,flush=True)
    save()
    try:
        import torch
        versions={k:md.version(k) for k in VERSIONS};state['versions']=versions;require(versions==VERSIONS and torch.cuda.is_available(),'Core dependency/CUDA mismatch')
        (out/'dependencies.txt').write_text('\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in md.distributions() if d.metadata['Name']))+'\n')
        for j,seed in enumerate(a.seeds):
            require(shutil.disk_usage(out).free>=5*2**30,'Less than 5 GiB free; preserve evidence')
            state['active_job']=f'seed_{seed}';save()
            heading=VIDEO_HEADINGS[seed];folder=out/f'seed_{seed}';folder.mkdir();path=folder/'result.json';cmd=[sys.executable,str(worker),'--root',str(root),'--scripts',str(scripts),'--physical-archive',str(physical),'--checkpoint',str(ckpt),'--checkpoint-sha256',CKPT_SHA,'--steps',str(STEPS),'--num-envs',str(N),'--seed',str(seed),'--wind-speeds','0','43','--wind-mode','ou','--controller','cascade','--pi-kp','.75','--pi-ki','.375','--wake-hz','500','--batch-limit','32','--first-heading',str(heading),'--output',str(path)]
            if a.uncapped_gusts:cmd+=['--uncapped-gusts']
            if not a.no_video and j<4:cmd+=['--video']
            if j==0:subprocess.run(cmd+['--preflight'],check=True)
            print(f'\nSEED {seed} ({j+1}/{len(a.seeds)}) video heading {heading}',flush=True);t=time.monotonic()
            with (folder/'run.log').open('w') as log:
                proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                try:
                    for line in proc.stdout:
                        log.write(line);log.flush()
                        if line.startswith(('[RAMP]','[VIDEO]')):print(line,end='',flush=True)
                    require(proc.wait()==0,'Worker failed; inspect '+str(folder/'run.log'))
                except BaseException:
                    if proc.poll() is None:proc.terminate();proc.wait()
                    raise
            rr,rec=audit(path,m,seed,heading,a.uncapped_gusts);rows.extend(rr);rec['wall_seconds']=time.monotonic()-t;state['records'].append(rec);save()
            if not a.no_video and j<4:
                videos=list(folder.rglob('*.mp4'));require(any(v.stat().st_size>0 for v in videos),'Expected video missing')
            print(f'COMPLETED seed={seed} falls={sum(r["fall"] for r in rr)} survived={sum(r["survived_horizon"] for r in rr)}/{N}',flush=True)
        state['status']='completed';state['active_job']=None
    except KeyboardInterrupt:state['status']='interrupted';print('Interrupted; completed evidence retained',flush=True)
    except Exception as e:state['status']='error';state['error']=repr(e);raise
    finally:
        state['wall_seconds']=time.monotonic()-start;save();plot(out,rows,summarize(rows)[1]);bundle()

if __name__=='__main__':main()

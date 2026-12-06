#!/usr/bin/env python3
"""Frozen Step81 ramp experiment; generate isolated worker from hash-pinned Step79.
HD demonstration variant. No training or edits to existing project code. First episode only; right censor no fall.
"""
import argparse,csv,hashlib,importlib.util,importlib.metadata as md,json,math,os,shutil,subprocess,sys,time,zipfile
from pathlib import Path
SOURCE='g1_step79_pi_authority.py'
SOURCE_SHA='159870483faf57201b179262b5f179c4d11874f9d949d81376ef0b1c02b99a49'
CKPT='runs/pure_sac/wind/20261203_171241_885022/sac_4096.pt'
CKPT_SHA='42a6a885ad1c459939157a5ce076197ca9be46e6beaef9e198e7508ff47e42f5'
STEPS=3850
N=32
SEEDS=(601,602,603,604)
VIDEO_HEADINGS={601:0.,602:90.,603:180.,604:270.}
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
    return np.clip(np.arange(steps,dtype=np.float64)*.02-2.,0.,70.)

def condition_table(speeds=(0.,70.)):
    headings=[FIRST_HEADING]+[h for h in (0.,90.,180.,270.) if h!=FIRST_HEADING]
    return [(70.,h,g,r) for h in headings for g in (.15,0.) for r in range(4)]

def prescribed_trace(speeds,seed,steps=3850,mode='ou'):
    import numpy as np
    assert mode=='ou'
    q=np.asarray(condition_table(speeds)); theta=np.deg2rad(q[:,1]); direction=np.stack((np.cos(theta),np.sin(theta),np.zeros(len(q))),1)
    mean=nominal_trace(steps); out=mean[:,None,None]*direction[None,:,:]
    # Unit-variance OU state; amplitude scales with the instantaneous nominal ramp.
    # Zero wind during calm, no independent stochastic wind until ramp begins.
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),9501])); z=np.zeros((len(q),2)); decay=np.exp(-.02/.8)
    for k in range(1,steps):
        z=decay*z+np.sqrt(1-decay**2)*rng.standard_normal(z.shape)
        out[k,:,:2]+=mean[k]*q[:,2,None]*z
    if CAP_GUSTS:
        norm=np.linalg.norm(out,axis=-1);out*=np.minimum(1.,70./np.maximum(norm,1e-12))[...,None]
    return out

def score_rollouts(a,settings,speeds=(0.,70.),wind_mode='ou',seed=601):
    import numpy as np
    q=a['conditions'];T,N=a['control_fall'].shape
    assert T==3850 and N==32 and np.array_equal(q,np.asarray(condition_table(speeds)))
    expected=prescribed_trace(speeds,seed,T,wind_mode)
    actual=a['control_wind_reference_world_mps']
    if np.max(np.abs(actual-expected))>2e-4:raise RuntimeError('Prescribed ramp wind telemetry mismatch')
    if CAP_GUSTS and np.linalg.norm(actual,axis=-1).max()>70.0002:raise RuntimeError('Reference cap exceeded')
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
        strict=bool(survived and forward>=.4 and rmse<=.25 and wrmse<=.25 and height>=.65 and 30.8-1e-6<=progress<=46.2+1e-6 and abs(lateral)<=.5 and heading_err<=10 and cross==0)
        torso=np.linalg.norm(a['control_wind_torso_world_mps'][:valid,i],axis=-1);force=np.linalg.norm(a['control_wind_net_force_world_n'][:valid,i],axis=-1)
        rows.append(dict(env_id=i,heading_deg=float(heading),gust_fraction=float(gust),replica=int(replica),steps=n,valid_steps=valid,fall=int(fall),timeout=int(timeout),survived_horizon=int(survived),strict_success=int(strict),status='fall' if fall else 'unexpected_timeout' if timeout else 'right_censored_at_horizon',event_time_s=n*.02 if fall else None,nominal_wind_at_fall_mps=float(mean[n-1]) if fall else None,actual_reference_at_fall_mps=float(wind[-1]) if fall else None,last_preterminal_torso_mps=float(torso[-1]) if fall and valid else None,last_preterminal_force_n=float(force[-1]) if fall and valid else None,max_nominal_exposed_mps=float(mean[n-1]),peak_reference_mps=float(wind.max()),peak_torso_wind_mps=float(torso.max()) if valid else None,peak_force_n=float(force.max()) if valid else None,net_forward_m=float(progress),final_lateral_m=float(lateral),mean_abs_heading_error_deg=heading_err,forward_mps=forward,rmse_mps=rmse,world_velocity_rmse_mps=wrmse,mean_pelvis_height_m=height,crossing_steps=cross))
    groups=[]
    for heading,gust in sorted(set(tuple(x[1:3]) for x in q)):
        rr=[r for r in rows if (r['heading_deg'],r['gust_fraction'])==(heading,gust)];nn=len(rr);strict=sum(r['strict_success'] for r in rr);surv=sum(r['survived_horizon'] for r in rr)
        groups.append(dict(heading_deg=float(heading),gust_fraction=float(gust),rollouts=nn,strict_successes=strict,survived=surv,falls=sum(r['fall'] for r in rr),crossing_steps=sum(r['crossing_steps'] for r in rr),condition_pass=bool(strict/nn>=.85 and surv/nn>=.95)))
    return rows,groups

'''

def build_worker(s, record_steady=False):
    start=s.index('def condition_table(');end=s.index('def directional_scales(',start);s=s[:start]+(RAMP_CODE.replace('for g in (.15,0.)','for g in (0.,.15)') if record_steady else RAMP_CODE)+s[end:]
    s=rep(s,"0 <= x <= 43 for x in a.wind_speeds","0 <= x <= 70 for x in a.wind_speeds")
    s=rep(s,"at most 43 m/s","at most 70 m/s")
    s=rep(s,"in [0,43] m/s","in [0,70] m/s")
    s=rep(s,"choices=(64,), default=64","choices=(32,), default=32")
    s=rep(s,"choices=(1000,), default=1000","choices=(3850,), default=3850")
    s=rep(s,"default=[24.,26.]","default=[0.,70.]")
    s=rep(s,"    p.add_argument('--output', type=Path, required=True)","    p.add_argument('--first-heading',type=float,choices=(0.,90.,180.,270.),default=0.)\n    p.add_argument('--uncapped-gusts',action='store_true')\n    p.add_argument('--output', type=Path, required=True)")
    s=rep(s,"    a = p.parse_args()","    a = p.parse_args()\n    global FIRST_HEADING,CAP_GUSTS\n    FIRST_HEADING=a.first_heading;CAP_GUSTS=not a.uncapped_gusts\n    if sorted(a.wind_speeds)!=[0.,70.] or a.wind_mode!='ou':p.error('Ramp requires [0,70] and OU mode')")
    s=rep(s,"cfg.scene.num_envs=a.num_envs; cfg.seed=a.seed","cfg.scene.num_envs=a.num_envs; cfg.seed=a.seed; cfg.episode_length_s=79.")
    s=rep(s,"            self._wind_speed.copy_(self._fixed_speed)","            self._fixed_speed.fill_(min(70.,max(0.,idx*.02-2.)))\n            self._wind_speed.copy_(self._fixed_speed)")
    s=rep(s,"                if (k+1)%100==0:print(f\"[PILOT] step={k+1} falls={stats['falls']} timeouts={stats['timeouts']} refreshes={stats['refreshes']} writes={stats['writes']}\",flush=True)","                if (k+1)%100==0:\n                    first=np.any(np.asarray([x['fall']|x['timeout'] for x in locomotion]),axis=0)\n                    by_direction=' '.join(f'{int(h)}deg:{sum(not first[i] for i,c in enumerate(env.conditions) if c[1]==h and c[2]==0.)}/4 steady,{sum(not first[i] for i,c in enumerate(env.conditions) if c[1]==h and c[2]==.15)}/4 gust' for h in (0.,90.,180.,270.))\n                    print(f'[RAMP] step={k+1}/{a.steps} t={(k+1)*.02:.2f}s nominal={min(70.,max(0.,k*.02-2.)):.2f}m/s first-episode active={int((~first).sum())}/{a.num_envs} | {by_direction}',flush=True)")
    s=rep(s,"wind_mps=float(speed),heading_deg=float(heading)","ramp_ceiling_mps=float(speed),heading_deg=float(heading)")
    s=rep(s,"((cmd[m]<.25)|(cmd[m]>.75))","((cmd[m]<.15)|(cmd[m]>.80))")
    s=rep(s,"result['note']='Step 79 experimental PI authority test; frozen SAC; extrapolation beyond training command range; no physical calibration or promotion.'","result['note']='Step 95: extended wind-to-failure ramp, first episode only. Frozen Step81, nominal loading, no physical calibration. Terminal pose/force excluded. No exact steady-wind failure threshold.';result['ramp']=dict(warmup_s=2.,ramp_rate_mps_per_s=1.,hold_s=5.,ceiling_mps=70.,cap_gusts=CAP_GUSTS,episode_horizon_s=77.)")
    # Only modify the generated worker's rendering setup, after the stock recorder config.
    s=rep(s,"        filename_prefix='adaptive_live')", "        filename_prefix='adaptive_live')\n        import g1_wind_sac_14.recording as recording_hd\n        recording_hd._CAMERA_EYE_OFFSET = (1.55, -2.00, 0.75)\n        recording_hd._CAMERA_TARGET_OFFSET = (0.0, 0.0, 0.12)\n        vis=cfg.sim.visualizer_cfgs[0]\n        vis.window_width=1920\n        vis.window_height=1080\n        vis.eye=(1.55,-2.00,1.52)\n        vis.lookat=(0.,0.,.89)\n        vis.focal_length=18.0\n        print('[HD] 1920x1080 native render; closer tracking camera',flush=True)")
    # Remove unused original campaign to avoid accidental execution or audit using old contract.
    s=s[:s.index('# --- Overnight orchestration')]+"\nif __name__=='__main__':\n    evaluator_main()\n"

    # Diagnostics only: no change to policy, force law, wind, or full-run scoring.
    s=rep(s,"import argparse\n", "import argparse\nimport os\nimport faulthandler\nfaulthandler.enable(all_threads=True)\n")
    s=rep(s,"        with torch.no_grad():\n            for k in range(a.steps):", """        first_seen=np.zeros(a.num_envs,dtype=bool)
        partial_path=a.output.parent/'partial_control.npz'
        events_path=a.output.parent/'first_events.jsonl'
        memory_path=a.output.parent/'memory.jsonl'
        def append_jsonl(path, row):
            with path.open('a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\\n');f.flush();os.fsync(f.fileno())
        def snapshot(k):
            # Prefix only, never passed off as a completed result.npz.
            payload={'control_'+key:np.asarray([r[key] for r in locomotion]) for key in locomotion[0]}
            payload.update(initial_state)
            payload['initial_root_pos_local_m']=initial
            payload['conditions']=np.asarray(env.conditions,dtype=np.float64)
            payload['completed_steps']=np.asarray(k+1)
            payload['seed']=np.asarray(a.seed)
            payload['sampled_reference_relative']=np.asarray([r['relative'] for r in samples if r['step']<=k])
            payload['sampled_reference_step']=np.asarray([r['step'] for r in samples if r['step']<=k])
            payload['sampled_reference_substep']=np.asarray([r['substep'] for r in samples if r['step']<=k])
            tmp=partial_path.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f,**payload);f.flush();os.fsync(f.fileno())
            os.replace(tmp,partial_path)
            status={}
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith(('VmRSS:','VmHWM:','VmSize:')):status[line.split(':')[0]]=line.split(':',1)[1].strip()
            free,total=torch.cuda.mem_get_info(device)
            append_jsonl(memory_path,dict(completed_steps=k+1,process=status,gpu_free_mib=free/2**20,gpu_total_mib=total/2**20,torch_allocated_mib=torch.cuda.memory_allocated(device)/2**20,torch_reserved_mib=torch.cuda.memory_reserved(device)/2**20,depth_buffer_mib=env.pipe.depth_capacity*4/2**20,reference_max=float(payload['sampled_reference_relative'].max())))
        with torch.no_grad():
            for k in range(a.steps):""")
    s=rep(s,"                final=extra['final_obs']['policy'] if bool(done.any()) else None", """                last=locomotion[-1];new=(last['fall']|last['timeout']) & ~first_seen
                for i in np.flatnonzero(new):
                    i=int(i);condition=env.conditions[i]
                    evt=dict(seed=a.seed,env_id=i,heading_deg=float(condition[1]),gust_fraction=float(condition[2]),replica=int(condition[3]),event_time_s=(k+1)*.02,nominal_reference_mps=float(min(70.,max(0.,k*.02-2.))),actual_reference_mps=float(np.linalg.norm(last['wind_reference_world_mps'][i])),fall=bool(last['fall'][i]),timeout=bool(last['timeout'][i]),last_preterminal_torso_mps=float(np.linalg.norm(locomotion[-2]['wind_torso_world_mps'][i])) if k else None,last_preterminal_force_n=float(np.linalg.norm(locomotion[-2]['wind_net_force_world_n'][i])) if k else None)
                    append_jsonl(events_path,evt);print('[FIRST EVENT]',json.dumps(evt),flush=True)
                first_seen |= new
                if (k+1)%100==0 or bool(new.any()) or k+1==a.steps:snapshot(k)
                final=extra['final_obs']['policy'] if bool(done.any()) else None""")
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
        rows,groups=m.score_rollouts(a,d['scoring_settings'],[0.,70.],'ou',seed)
        require(rows==d['rollouts'] and groups==d['conditions'],'Scoring mismatch')
        require(not any(r['timeout'] for r in rows),'Unexpected early timeout; not a fall')
        P,C,O=a['P'],a['C'],a['O'];F,M=a['candidate'][...,:3],a['candidate'][...,3:];f,mom=a['reference'][...,:3],a['reference'][...,3:];ground=P[:,:,0].copy();ground[:,:,2]=O[:,:,2];arm=C-ground[:,:,None];df,dm=F-f,M-mom;dg=dm+np.cross(arm,df);mg=mom+np.cross(arm,f)
        norm=lambda x:np.linalg.norm(x.reshape(x.shape[0],x.shape[1],-1),axis=-1)
        ab=np.stack((norm(df.sum(2)),norm(dg.sum(2)),norm(df),norm(dm)),axis=-1);den=np.stack((norm(f.sum(2)),norm(mg.sum(2)),norm(f),norm(mom)),axis=-1);rel=ab/np.maximum(den,1e-12)
        require(rel.shape==(expected_count//N,N,4) and np.max(rel)<=.05 and np.allclose(rel,a['relative'],rtol=1e-12,atol=1e-12),'Independent aerodynamic audit failed')
        require(np.max(np.abs(a['control_action']))<=1.000001 and np.max(np.abs(a['control_pi_reference_vx']-.5))<=.350001,'Action/PI contract mismatch')
        traces=[]
        for r in rows:
            i=r['env_id'];n=r['valid_steps'];prev=a['initial_root_pos_local_m'][i];p=a['control_root_pos_local_m'][:n,i];v=np.diff(np.vstack((prev,p)),axis=0)/.02
            # 10 Hz telemetry; terminal event retained in rollouts.csv separately.
            for k in sorted(set(range(0,n,5))|({n-1} if n else set())):
                U=a['control_wind_reference_world_mps'][k,i];t=a['control_wind_torso_world_mps'][k,i];Fnet=a['control_wind_net_force_world_n'][k,i]
                traces.append(dict(seed=seed,env_id=i,heading_deg=r['heading_deg'],gust_fraction=r['gust_fraction'],replica=r['replica'],state_time_s=(k+1)*.02,wind_sample_time_s=k*.02,nominal_reference_mps=float(min(70,max(0,k*.02-2))),wind_reference_x_mps=float(U[0]),wind_reference_y_mps=float(U[1]),wind_reference_mps=float(np.linalg.norm(U)),torso_wind_mps=float(np.linalg.norm(t)),net_force_n=float(np.linalg.norm(Fnet)),world_forward_mps=float(v[k,0]),world_lateral_mps=float(v[k,1]),forward_m=float(p[k,0]-prev[0]),lateral_m=float(p[k,1]-prev[1]),pelvis_height_m=float(p[k,2]),yaw_deg=float(np.rad2deg(a['control_root_yaw_rad'][k,i])),lean_deg=float(np.linalg.norm(a['control_lean_deg'][k,i])),pi_reference_mps=float(a['control_pi_reference_vx'][k,i]),pi_saturated=int(a['control_pi_saturated'][k,i])))
    write_csv(path.parent/'telemetry_10hz.csv',traces)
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
            for w in range(71):
                # Surviving through the control step at which ramp first attains w.
                k=round((w+2)/.02);alive=sum(r['steps']>k and not(r['fall'] and r['steps']==k+1) for r in rr)
                curve.append(dict(heading_deg=h,gust_fraction=g,nominal_reference_mps=w,rollouts=len(rr),surviving_through_first_exposure=alive,survival_fraction=alive/len(rr)))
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
            if r:ax.step([x['nominal_reference_mps'] for x in r],[100*x['survival_fraction'] for x in r],where='post',label=f'{int(h)} deg / '+('OU' if g else 'steady'),linestyle='--' if g else '-')
    ax.set(xlabel='Nominal reference ramp (m/s at 10 m)',ylabel='First-episode survival (%)',ylim=(0,103),title='Frozen Step 81: survival along wind ramp');ax.grid(alpha=.25);ax.legend(ncol=2);fig.tight_layout();fig.savefig(out/'ramp_survival.png',dpi=160);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof');p.add_argument('--scripts',type=Path);p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--uncapped-gusts',action='store_true');p.add_argument('--record-steady',action='store_true',help='Record steady ramp rather than OU gusts; both modes evaluated');p.add_argument('--no-video',action='store_true');p.add_argument('--batch-limit',type=int,choices=(8,16,32),default=32);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    require(not a.uncapped_gusts,'Use capped 70 m/s for this campaign');require(len(set(a.seeds))==len(a.seeds) and all(s in VIDEO_HEADINGS for s in a.seeds),'Invalid seeds');root=a.root.resolve();scripts=(a.scripts or root/'G1script').resolve();source=scripts/SOURCE
    plan=dict(seeds=a.seeds,recorded_mode="steady" if a.record_steady else "OU gusts",video_headings_deg={str(seed):VIDEO_HEADINGS[seed] for seed in a.seeds},rollouts=N*len(a.seeds),duration_s=77,envs=N,steps=STEPS,batch_limit=a.batch_limit,replicas_per_seed_condition=4,nominal_cap_mps=70,instantaneous_cap=not a.uncapped_gusts,wind_mode='steady and OU',controller='cascade',kp=.75,ki=.375,pi_limit=.35,checkpoint=CKPT,checkpoint_sha=CKPT_SHA,source_sha=SOURCE_SHA,video=not a.no_video, purpose='Exploratory out-of-range wind-to-failure screen', camera=dict(width=1920,height=1080,eye_offset=[1.55,-2.,.75],target_offset=[0.,0.,.12],focal_length=18.))
    if a.dry_run:
        require(sha(source)==SOURCE_SHA,'Original evaluator changed');build_worker(source.read_text(),a.record_steady)
        print(json.dumps(plan,indent=2));return
    require(sha(source)==SOURCE_SHA,'Original evaluator changed');ckpt=root/CKPT;require(sha(ckpt)==CKPT_SHA,'Final checkpoint changed');physical=root/'Research_evidence/g1_physical_aero_audit.zip';require(physical.is_file(),'Missing consolidated physical archive: '+str(physical))
    out=root/'Shielding eval'/('Step95_Wind_to_failure_1080p_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False);worker=out/'g1_ramp_worker.py';worker.write_text(build_worker(source.read_text(),a.record_steady));shutil.copy2(__file__,out/'campaign.py');m=load_worker(worker)
    state=dict(status='running',plan=plan,records=[],worker_sha=sha(worker));rows=[];start=time.monotonic()
    def save():
        atomic(out/'summary.json',state);write_csv(out/'all_rollouts.csv',rows);g,c=summarize(rows);write_csv(out/'direction_summary.csv',g);write_csv(out/'survival_by_wind.csv',c)
    def bundle():
        dest=root/'Research_evidence'/('G1_step95_wind_to_failure_review_'+out.name.rsplit('_',2)[-2]+'_'+out.name.rsplit('_',1)[-1]+'.zip');dest.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file() and f.suffix in ('.py','.json','.jsonl','.csv','.log','.png','.txt') and '__pycache__' not in f.parts:z.write(f,f.relative_to(out))
        print('REVIEW ZIP:',dest,flush=True)
    save()
    try:
        import torch
        versions={k:md.version(k) for k in VERSIONS};state['versions']=versions;require(versions==VERSIONS and torch.cuda.is_available(),'Core dependency/CUDA mismatch')
        (out/'dependencies.txt').write_text('\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in md.distributions() if d.metadata['Name']))+'\n')
        for j,seed in enumerate(a.seeds):
            require(shutil.disk_usage(out).free>=5*2**30,'Less than 5 GiB free; preserve evidence')
            state['active_job']=f'seed_{seed}';save()
            heading=VIDEO_HEADINGS[seed];folder=out/f'seed_{seed}';folder.mkdir();path=folder/'result.json';cmd=[sys.executable,str(worker),'--root',str(root),'--scripts',str(scripts),'--physical-archive',str(physical),'--checkpoint',str(ckpt),'--checkpoint-sha256',CKPT_SHA,'--steps',str(STEPS),'--num-envs',str(N),'--seed',str(seed),'--wind-speeds','0','70','--wind-mode','ou','--controller','cascade','--pi-kp','.75','--pi-ki','.375','--wake-hz','500','--batch-limit',str(a.batch_limit),'--first-heading',str(heading),'--output',str(path)]
            if a.uncapped_gusts:cmd+=['--uncapped-gusts']
            if not a.no_video and j<4:cmd+=['--video']
            if j==0:subprocess.run(cmd+['--preflight'],check=True)
            print(f'\nSEED {seed} ({j+1}/{len(a.seeds)}) video heading {heading}',flush=True);t=time.monotonic()
            with (folder/'run.log').open('w') as log:
                proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={**os.environ,'PYTHONFAULTHANDLER':'1','PYTHONUNBUFFERED':'1'})
                try:
                    for line in proc.stdout:
                        log.write(line);log.flush()
                        if line.startswith(('[RAMP]','[VIDEO]','[FIRST EVENT]')):print(line,end='',flush=True)
                    rc=proc.wait();state['worker_returncode']=rc;save()
                    if rc!=0:
                        import signal
                        sig=signal.Signals(-rc).name if rc<0 and -rc in signal.valid_signals() else None
                        state['worker_signal']=sig;save()
                        raise RuntimeError(f'Worker exited {rc} ({sig}); inspect {folder / "run.log"}')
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
        state['wall_seconds']=time.monotonic()-start;save();
        if rows:plot(out,rows,summarize(rows)[1])
        bundle()

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Roadmap: frozen checkpoint screens, controller ablations, regression, OU and load sensitivity.
No training, no checkpoints saved, no edits to project sources. Run using IsaacLab's uv env.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
import time
import zipfile

EXPECTED = {
    'helper': '92d1e3a9bd46fb98782249cd58d82c5b5a6aea5f1c66640487e1ce139376cf3b',
    'archive': 'acb7f94bc776e93a7a28758593b56e61f9d955457726b906d906e88dcfb51c24',
    'fixture': '44db8c2981bf2780e058a96df69644d512c6b3f2b63a1bd2c1d53c015802a8cf',
    'checkpoint': '2485d701dafbcc6a1963ce0ffbfd505e0f890d0539095d73ae8502020d6a359c',
    'env': '26849446f92c47dcb70546dea69576cde0adcd0b1ec718c70b2dfdfcf122b41b',
}

def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod

def effective_wind(mean, gust):
    # Training wind is an unsheared, per-environment vector; helper applies
    # the panel-height shear exactly once. Do not feed env._body_wind here.
    return mean + gust

class PilotSchedule:
    """500 Hz pressure; selectable wake refresh frequency, no wrench holds."""
    def __init__(self, wake_hz):
        self.period = {100: 5, 250: 2, 500: 1}[wake_hz]
        self.invalidate(); self.begin()
    def invalidate(self): self.valid = False
    def begin(self): self.j = 0
    def action(self):
        if not 0 <= self.j < 10: raise RuntimeError('Unexpected substep')
        refresh = not self.valid or self.j % self.period == 0
        self.valid = True; self.j += 1
        return 'refresh' if refresh else 'pressure'
    def end(self):
        if self.j != 10: raise RuntimeError('Unexpected wind call count')

def worst_error_context(F,M,G,N,c,p,o,err,u):
    # F,M are fresh; G,N are candidate. Keep original relative normalization.
    import torch
    origin=p[:,0].clone();origin[:,2]=o[:,2]
    arm=c-origin[:,None];FM=M+torch.cross(arm,F,dim=-1);GM=N+torch.cross(arm,G,dim=-1)
    norm=lambda a:torch.linalg.vector_norm(a,dim=-1)
    pairs={
        'net_force_error':(norm((G-F).sum(1)),norm(F.sum(1))),
        'net_moment_error':(norm((GM-FM).sum(1)),norm(FM.sum(1))),
        'body_force_error':(norm(G-F).sum(1),norm(F).sum(1)),
        'body_ground_moment_error':(norm(GM-FM).sum(1),norm(FM).sum(1)),
    }
    out={}
    for key,(num,den) in pairs.items():
        if not torch.allclose(num/den.clamp_min(1e-8),err[key],rtol=1e-5,atol=1e-7):
            raise RuntimeError('Independent metric reconstruction mismatch: '+key)
        i=int(err[key].argmax())
        out[key]=dict(env_id=i,absolute_error=float(num[i]),reference_magnitude=float(den[i]),relative_error=float(err[key][i]),reference_wind_mps=float(norm(u)[i]))
    return out

def resolution_groups(wind, limit, threshold=2.0):
    """Partition by actual unsheared wind magnitude, not target wind; no state omitted."""
    import torch
    low = torch.linalg.vector_norm(wind, dim=-1) <= threshold
    for full, mask in ((True, low), (False, ~low)):
        ids = torch.nonzero(mask, as_tuple=False).flatten()
        for batch in ids.split(limit):
            if batch.numel():
                yield full, batch


def condition_table(speeds=(22.,20.)):
    # Env 0: highest reference speed, tailwind with 15% gust.
    return [(speed, heading, gust, replica) for speed in sorted(speeds, reverse=True)
            for heading in (0.,90.,180.,270.) for gust in (.15,0.) for replica in range(4)]

def prescribed_trace(speeds, seed, steps=1000, mode='sinusoid'):
    """Fixed direction/mean; OU is a separate holdout, NOT training's resampled mean."""
    import numpy as np
    q=np.asarray(condition_table(speeds),dtype=np.float64)
    theta=np.deg2rad(q[:,1]); direction=np.stack((np.cos(theta),np.sin(theta),np.zeros(len(q))),1)
    if mode=='sinusoid':
        t=np.arange(steps,dtype=np.float64)*.02
        phase=2*np.pi*np.remainder(q[:,3]*.6180339887498948,1.)
        return (q[:,0]*(1+q[:,2]*np.sin(2*np.pi*t[:,None]/8.+phase)))[...,None]*direction[None]
    if mode!='ou': raise ValueError(mode)
    rng=np.random.default_rng(np.random.SeedSequence([int(seed), 7201]))
    mean=q[:,0,None]*direction
    out=np.repeat(mean[None],steps,axis=0); gust=np.zeros((len(q),2))
    decay=np.exp(-.02/.8); sigma=q[:,0]*q[:,2]
    for k in range(1,steps):
        gust=decay*gust+np.sqrt(1-decay**2)*sigma[:,None]*rng.standard_normal(gust.shape)
        out[k,:,:2]+=gust
    return out


def score_rollouts(a, settings, speeds=(22.,20.), wind_mode='sinusoid', seed=66):
    import numpy as np
    q=a['conditions']; T,N=a['control_fall'].shape
    assert T==1000 and N==64 and np.array_equal(q,np.asarray(condition_table(speeds)))
    # Check the wind actually applied over the full horizon. Each control step
    # holds the prescribed wind over all ten physics substeps.
    expected=prescribed_trace(speeds,seed,T,wind_mode)
    if np.max(np.abs(a['control_wind_reference_world_mps']-expected))>2e-4:
        raise RuntimeError('Prescribed wind telemetry mismatch')
    rows=[]
    for i,(speed,heading,gust,replica) in enumerate(q):
        done=a['control_fall'][:,i]|a['control_timeout'][:,i]
        ends=np.flatnonzero(done); n=int(ends[0]+1) if len(ends) else T
        fall=bool(a['control_fall'][n-1,i]); survived=n==T and not fall
        pos=a['control_root_pos_local_m'][:n,i].astype(np.float64)
        start=a['initial_root_pos_local_m'][i].astype(np.float64)
        v=a['control_root_lin_vel_b_mps'][:n,i].astype(np.float64)
        wv=np.diff(np.vstack((start,pos)),axis=0)/.02
        yaw=a['control_root_yaw_rad'][:n,i].astype(np.float64)
        heading_err=float(np.rad2deg(np.mean(np.abs(np.arctan2(np.sin(yaw),np.cos(yaw))))))
        progress,lateral=(pos[-1]-start)[:2]
        forward=float(v[:,0].mean());rmse=float(np.sqrt(np.mean((v[:,0]-.5)**2+v[:,1]**2)))
        world_rmse=float(np.sqrt(np.mean((wv[:,0]-.5)**2+wv[:,1]**2)))
        height=float(pos[:,2].mean());cross=int(np.sum((a['control_foot_separation_m'][:n,i]<0)|(a['control_knee_separation_m'][:n,i]<0)))
        frac=float(settings['gate_min_speed_fraction']);lim=float(settings['gate_max_rmse']);hmin=float(settings['gate_min_height'])
        directional=survived and forward>=.5*frac and rmse<=lim and height>=hmin and cross<=.01*n and progress>=.5*frac*n*.02 and abs(lateral)<=.5 and heading_err<=10 and world_rmse<=lim
        strict=directional and 8-1e-6<=progress<=12+1e-6 and abs(lateral)<=.5 and heading_err<=10 and rmse<=.25 and world_rmse<=.25 and forward>=.4 and height>=.65
        rows.append(dict(env_id=i,wind_reference_mps=float(speed),heading_deg=float(heading),gust_fraction=float(gust),replica=int(replica),steps=n,fall=int(fall),survived_horizon=int(survived),directional_success=int(directional),strict_success=int(strict),net_forward_m=float(progress),final_lateral_m=float(lateral),mean_abs_heading_error_deg=heading_err,forward_mps=forward,rmse_mps=rmse,world_velocity_rmse_mps=world_rmse,mean_pelvis_height_m=height,crossing_steps=cross,peak_torso_wind_mps=float(np.linalg.norm(a['control_wind_torso_world_mps'][:n,i],axis=1).max())))
    groups=[]
    for speed,heading,gust in sorted(set(tuple(x[:3]) for x in q)):
        rr=[r for r in rows if (r['wind_reference_mps'],r['heading_deg'],r['gust_fraction'])==(speed,heading,gust)]
        n=len(rr); strict=sum(r['strict_success'] for r in rr); surv=sum(r['survived_horizon'] for r in rr); cross=sum(r['crossing_steps'] for r in rr)
        groups.append(dict(wind_reference_mps=float(speed),heading_deg=float(heading),gust_fraction=float(gust),rollouts=n,strict_successes=strict,survived=surv,falls=sum(r['fall'] for r in rr),crossing_steps=cross,condition_pass=bool(strict/n>=.85 and surv/n>=.95 and cross==0)))
    return rows,groups

def directional_scales(conditions, longitudinal_scale):
    # Prescribed airflow heading in the world/mission frame, not current robot yaw.
    # An intervention on the whole computed wrench, not a new pressure law.
    import numpy as np
    q=np.asarray(conditions)
    if q.ndim!=2 or q.shape[1]!=4 or not np.isin(q[:,1],[0.,90.,180.,270.]).all():
        raise ValueError('Expected cardinal airflow conditions')
    return np.where(np.isin(q[:,1],[0.,180.]),longitudinal_scale,1.0).astype(np.float32)

def evaluator_main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--scripts', type=Path, default=Path.home()/'Downloads/G1script')
    p.add_argument('--num-envs', type=int, choices=(64,), default=64)
    p.add_argument('--steps', type=int, choices=(1000,), default=1000)
    p.add_argument('--seed', type=int, default=66)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--checkpoint-sha256', required=True, help='Expected SHA-256 of the candidate checkpoint')
    p.add_argument('--wind-speeds', type=float, nargs=2, default=[24.,26.], metavar=('LOW','HIGH'), help='Two distinct nonnegative reference wind speeds, at most 43 m/s')
    p.add_argument('--controller',choices=('cascade','no_pi','no_path','actor_only'),default='cascade')
    p.add_argument('--wind-mode',choices=('sinusoid','ou'),default='sinusoid')
    p.add_argument('--load-scale',type=float,default=1.0,choices=(.8,1.,1.2),help='Sensitivity only: multiply all aerodynamic force and moment by factor; not physical calibration')
    p.add_argument('--longitudinal-scale',type=float,choices=(1.,1.35,1.55,1.8),default=1.,help='Multiply head/tail wind wrenches only; crosswinds unchanged. Not physical calibration.')
    p.add_argument('--shielding-beta', type=float, choices=(0.,0.175,0.35), default=0.35, help='Inter-link wake amplitude; same-link visibility stays enabled')
    p.add_argument('--wake-hz', type=int, choices=(500,), default=500)
    p.add_argument('--physical-archive', type=Path, default=Path.home()/'g1_physical_aero_audit.zip')
    p.add_argument('--batch-limit',type=int,default=32,choices=(8,16,32,64))
    p.add_argument('--video', action='store_true', help='Record env 0 using native Newton GL MP4 recorder')
    p.add_argument('--preflight',action='store_true',help='Check all inputs and asset hashes without CUDA')
    p.add_argument('--pi-kp',type=float,default=.25)
    p.add_argument('--pi-ki',type=float,default=.125)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if sys.flags.optimize:p.error('Do not disable assertions')
    if not all(math.isfinite(v) and 0<=v<=1 for v in (a.pi_kp,a.pi_ki)):p.error('PI gains must be finite in [0,1]')
    if not all(math.isfinite(x) and 0 <= x <= 43 for x in a.wind_speeds) or len(set(a.wind_speeds)) != 2:
        p.error("--wind-speeds requires two distinct finite speeds in [0,43] m/s")
    a.wind_speeds = sorted(a.wind_speeds)
    pilot_hash = digest(Path(__file__))
    if a.load_scale!=1. or a.shielding_beta!=.35: p.error('Keep global load and shielding fixed')
    if a.controller not in ('cascade','no_pi'): p.error('Use cascade or no_pi for this campaign')
    if a.output.exists() or a.output.with_suffix('.npz').exists(): raise FileExistsError(a.output)
    if not a.output.parent.is_dir(): raise FileNotFoundError(a.output.parent)
    root = a.root.resolve()
    paths = dict(helper=a.scripts/'audit_g1_dynamic_wake_v2.py',
                 archive=root/'Shielding eval/g1_mesh_audit_20261130_113428_339661.zip',
                 fixture=a.scripts/'g1_wake_gpu_fixture.npz',
                 checkpoint=root/'runs/pure_sac/wind/20261129_123834_139393/sac_11500.pt',
                 env=root/'g1_wind_sac_14/env.py',
                 pipeline=a.scripts/'evaluate_g1_wake_pi.py')
    paths.update(wake_impl=a.scripts/'g1_adaptive_gpu_wake.py', gpu_impl=a.scripts/'g1_gpu_surface_fp32_pilot.py', ray_impl=a.scripts/'g1_local_flow_ray_stratified.py', reduced_impl=a.scripts/'g1_reduced_surface_audit.py', paired_impl=a.scripts/'g1_paired_surface_holdout.py')
    paths.update(wake_json=root/'Shielding eval'/'g1_adaptive_gpu_wake.json', wake_npz=root/'Shielding eval'/'g1_adaptive_gpu_wake.npz', adaptive_json=root/'Shielding eval'/'g1_adaptive_surface_gpu.json', adaptive_npz=root/'Shielding eval'/'g1_adaptive_surface_gpu.npz')
    paths['physical_archive']=a.physical_archive
    paths['candidate_checkpoint']=a.checkpoint.resolve()
    hashes = {k:digest(v) for k,v in paths.items()}
    expected = dict(EXPECTED, pipeline=PIPELINE_SHA, **{'wake_impl': '14bc0a4fb801aa5afae2d938216f50facc768b665cf3fbd01b62f4e9ce6da287', 'gpu_impl': 'af31b33d0224f64bbe3ee924f32f5726a9b12603ab149f7de1813e369441f477', 'ray_impl': '8cc0f768f819877ca2e75b9e00b2762b16e51b8098b8a72979ff09ce805e29d2', 'reduced_impl': '79505e5dcc33cee4842f2149a600f9944a45c2317624a52104125d8b910ae568', 'paired_impl': 'e29b299d769da5d2f200c2680e14aa3328803acda92cb416f0313b64fb49f762', 'wake_json': 'c2672b91ffa6bce6a7d50e45ae2c2389b5582b05800fdb8de3c77a8dfb2004ef', 'wake_npz': 'e5e4fb02170f86cacee9f1217c175d96073dbef3d3c854f1c40505146f4ae9ec', 'adaptive_json': 'd7adaf0b526858300a35cac34555ce8f2fb87ba590da38457f4e4c70b1d1d5ba', 'adaptive_npz': '684963d91afded51e05d98a4f6d24eafed54a0e5ccef986e09b477b42770e625', 'physical_archive': '99c9dba50927e7c5808f4175ee2a257f6369db5460235a41ac311b6e7753b361'})
    expected['candidate_checkpoint']=a.checkpoint_sha256.lower()
    if len(expected['candidate_checkpoint'])!=64 or any(c not in '0123456789abcdef' for c in expected['candidate_checkpoint']):
        p.error('--checkpoint-sha256 must contain 64 hexadecimal characters')
    if hashes != expected:
        raise RuntimeError('Input hash mismatch: '+str({k:(expected[k],v) for k,v in hashes.items() if v!=expected[k]}))
    for name, sha in TRAINING_SHA.items():
        if digest(root/name)!=sha: raise RuntimeError('Training source changed: '+name)
    with zipfile.ZipFile(paths['archive']) as z:
        for name in z.namelist():
            if not name.endswith('/') and (name in ('robot_assets/g1.xml','robot_assets/manifest.json') or name.startswith('robot_assets/meshes/')):
                if hashlib.sha256(z.read(name)).hexdigest()!=digest(root/name):
                    raise RuntimeError('Active mesh asset differs: '+name)
    if a.preflight:
        print(json.dumps({"preflight_pass":True,"hashes":hashes},indent=2)); return
    import numpy as np
    import torch
    import warp as wp
    sys.path.insert(0, str(root))
    from g1_wind_sac_14.cfg import G1WindSACEnvCfg
    from g1_wind_sac_14.env import G1WindSACEnv
    from g1_wind_sac_14.robot_contract import validate_checkpoint_contract
    from g1_wind_sac_14.locomotion import FORMAT, fixed_forward_command, enable_straight_heading, enable_longitudinal_feedback, enable_path_tracking
    from g1_wind_sac_14.history import ObservationHistory
    from g1_wind_sac_14.sac import DirectActor
    from g1_wind_sac_14.audit import exclusive_outcomes
    h = load_module('_wake_training_helper', paths['helper'])
    e = load_module('_wake_training_pipeline', paths['pipeline'])
    _,_,local,_ = h.load(paths['archive'])
    z = dict(np.load(paths['fixture'],allow_pickle=False))
    if not math.isclose(float(z['beta']),0.35,rel_tol=0,abs_tol=1e-7) or not math.isclose(float(z['recovery']),3.0,rel_tol=0,abs_tol=1e-7):
        raise RuntimeError('Unexpected reference wake constants')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(a.seed)
    baseline = torch.load(paths['checkpoint'],map_location='cpu',weights_only=True)
    validate_checkpoint_contract(baseline)
    scoring_settings = {k:baseline['training_args'][k] for k in ('gate_min_speed_fraction','gate_max_rmse','gate_min_height')}
    saved = torch.load(paths['candidate_checkpoint'],map_location='cpu',weights_only=True)
    validate_checkpoint_contract(saved)
    if baseline['format']!=FORMAT or tuple(baseline['dimensions'])!=(336,14) or baseline['sac_cfg']['history_len']!=4:
        raise RuntimeError('Original checkpoint interface mismatch')
    del baseline
    if saved['format']!=FORMAT or tuple(saved['dimensions'])!=(336,14) or saved['sac_cfg']['history_len']!=4:
        raise RuntimeError('Checkpoint interface mismatch')
    cfg = G1WindSACEnvCfg(); cfg.scene.num_envs=a.num_envs; cfg.seed=a.seed
    fixed_forward_command(cfg,.5); enable_straight_heading(cfg)
    cfg.commands.base_velocity.heading_control_stiffness=1.5
    if a.controller=='actor_only':
        # Preserve matched yaw reset, disable all command feedback.
        fixed_forward_command(cfg,.5)
    cfg.rewards.flat_orientation_l2.weight=-1.
    cfg.wind_enable=True; cfg.wind_model='panels'; cfg.wind_field='uniform'
    cfg.wind_min_mps=min(a.wind_speeds); cfg.wind_max_mps=max(a.wind_speeds); cfg.wind_calm_probability=0.
    cfg.wind_max_force_n=0.; cfg.wind_pressure_coefficient=1.; cfg.wind_reference_height_m=10.
    cfg.wind_shear_exponent=.14; cfg.wind_resample_s=12.; cfg.wind_ramp_s=2.
    stats=dict(refreshes=0,pressure_only=0,holds=0,writes=0,reset_batches=0,reset_envs=0,
               reset_refreshes=0,falls=0,timeouts=0,crossing_steps=0,temporal=[],composer=[],
               gust_nonzero_control_steps=0,calm_env_steps=0,full_resolution_env_substeps=0,adaptive_env_substeps=0,wake_batch_calls=0)
    times=[]; sampled=set(range(5)) | set(range(100,a.steps,100))
    samples=[]; cpu_checks=[]; locomotion=[]
    gate=json.loads(paths['wake_json'].read_text()); ad=json.loads(paths['adaptive_json'].read_text())
    assert gate['development_pass'] and gate['samples_total']==139264 and gate['selected_budgets']==ad['selected_budgets']
    impl=load_module('live_wake_impl',paths['wake_impl']); gpu=load_module('live_gpu_impl',paths['gpu_impl']); gpu.wp=wp
    ray=load_module('live_ray_impl',paths['ray_impl']); red=load_module('live_reduced_impl',paths['reduced_impl']); pair=load_module('live_paired_impl',paths['paired_impl'])
    wp.init()
    class LivePipeline:
        def __init__(self,device):
            from scipy.spatial import ConvexHull
            self.device=str(device);self.names=list(z['body_names']); self.nb=30; self.beta=float(a.shielding_beta);self.rec=float(z['recovery']);self.max_grid=[0,0]; self.depth_buffer=None; self.depth_capacity=0; self.depth_allocations=0
            names=self.names; self.trees={n:ray.tree(local[n]) for n in names}; self.full={n:pair.paired(red.samples,local[n],65536 if n=='torso_link' else 16384,2026+b)[0] for b,n in enumerate(names)}
            self.adaptive={n:self.full[n] if gate['selected_budgets'][n]==len(self.full[n][2]) else pair.paired(red.samples,local[n],gate['selected_budgets'][n],2026+b)[0] for b,n in enumerate(names)}
            self.kr=red.kernel(h,ray); self.width=z['width']; self.kernel=gpu.make_gpu();self.raster=impl.make_raster(wp)
            def arr(x,dt):return wp.array(np.ascontiguousarray(x),dtype=dt,device=self.device)
            def geom(samp):
                geo=gpu.flatten(self.trees,samp,names); perm=np.lexsort((geo['source'],geo['owner']))
                for n in ('x','normal','weight','source','owner'):geo[n]=geo[n][perm]
                return [arr(geo[n].astype(np.float32) if geo[n].dtype.kind=='f' else geo[n],dt) for n,dt in [('tri',wp.vec3),('lo',wp.vec3),('hi',wp.vec3),('nodes',wp.int32),('order',wp.int32),('roots',wp.int32),('x',wp.vec3),('normal',wp.vec3),('weight',wp.float32),('source',wp.int32),('owner',wp.int32)]],len(geo['weight'])
            self.candidate=geom(self.adaptive);self.reference=geom(self.full)
            assert self.candidate[1]==139264 and self.reference[1]==540672
            hv=[];hb=[]
            for b,n in enumerate(names):
                v=np.unique(local[n].reshape(-1,3),axis=0);v=v[ConvexHull(v).vertices];hv.append(v);hb.extend([b]*len(v))
            self.groups=h.grouped_hulls(np.concatenate(hv),np.array(hb),self.device)
            tri=np.concatenate([local[n] for n in names]);self.nt=len(tri);assert self.nt==394788
            self.rt=arr(tri.reshape(-1,3).astype(np.float32),wp.vec3);self.ow=arr(np.repeat(np.arange(30),[len(local[n]) for n in names]).astype(np.int32),wp.int32);self.wd=arr(self.width.astype(np.float32),wp.float32)
        def prepare(self,state):
            # Same frame, allocation and raster as Step 64.2. No temporal reuse.
            dev=self.device; E=len(state[0]);P,R,C,V,W,U,O,B,lo,sizes,speed=h.gpu_frames(tuple(x.float().contiguous() for x in state),self.groups,.0025)
            ny,nz=map(int,sizes.amax(0).tolist());assert 0<ny<=1024 and 0<nz<=1024,'grid overflow'
            self.max_grid=[max(self.max_grid[0],ny),max(self.max_grid[1],nz)]
            A=(B.transpose(1,2)[:,None]@R).reshape(-1,3,3).contiguous();T=(P@B).reshape(-1,3).contiguous();f=(speed/.1).clamp(0,1);bet=(self.beta*f*f*(3-2*f)).contiguous();lo=lo.contiguous();sizes=sizes.contiguous()
            # Reuse a contiguous prefix, preserving the actual raster strides and bounds.
            needed=E*30*ny*nz
            if needed>self.depth_capacity:
                self.depth_buffer=None
                self.depth_capacity=1 << (needed-1).bit_length()
                self.depth_buffer=torch.empty(self.depth_capacity,device=dev,dtype=torch.float32)
                self.depth_allocations+=1
            d=self.depth_buffer[:needed].view(E,30,ny,nz)
            d.fill_(-torch.inf)
            # Keep tensors alive across Warp launch; explicit sync at framework boundaries.
            torch.cuda.synchronize(dev)
            wp.launch(self.raster,dim=(E,self.nt),inputs=[self.rt,self.ow,wp.from_torch(A,dtype=wp.mat33),wp.from_torch(T,dtype=wp.vec3),wp.from_torch(lo),wp.from_torch(sizes),wp.from_torch(d.reshape(-1)),ny,nz,.0025],device=dev);wp.synchronize_device(dev)
            return P,R,C,V,W,U,O,B,lo,sizes,bet,d,ny,nz
        def pressure(self,st,full=False):
            P,R,C,V,W,U,O,B,lo,sizes,bet,d,ny,nz=st;E=len(P);dev=self.device;geom,N=self.reference if full else self.candidate
            pp=P.reshape(-1,3).contiguous();rr=R.reshape(-1,3,3).contiguous();cc=C.reshape(-1,3).contiguous();vv=V.reshape(-1,3).contiguous();ww=W.reshape(-1,3).contiguous();uu=U.contiguous();oo=O.contiguous();bb=B.contiguous()
            args=[wp.from_torch(pp,dtype=wp.vec3),wp.from_torch(rr,dtype=wp.mat33)]+[wp.from_torch(x,dtype=wp.vec3) for x in (cc,vv,ww,uu,oo)]+[wp.from_torch(bb,dtype=wp.mat33),wp.from_torch(lo),wp.from_torch(d.reshape(-1)),self.wd,wp.from_torch(bet),wp.from_torch(sizes),ny,nz,30,self.rec,.14]
            outw=wp.zeros((E*30,6),dtype=wp.float32,device=dev);counts=wp.zeros((E*30,2),dtype=wp.int32,device=dev);torch.cuda.synchronize(dev)
            wp.launch(self.kernel,dim=(E,N),inputs=geom+args+[0,outw,counts],device=dev);wp.synchronize_device(dev)
            y=wp.to_torch(outw).reshape(E,30,6);return y[...,:3].contiguous(),y[...,3:].contiguous()
        def cpu_reference(self,state):
            s=tuple(x[0].detach().cpu().numpy().astype(np.float64) for x in state)
            p,R,c,v,w,u,o=s;anchor=p[0].copy();s=(p-anchor,R,c-anchor,v,w,u,o-anchor)
            setup=h.setup(local,self.names,*[s[j] for j in (0,1,2,3,5,6)],10.,.14,.25,.0025)
            F,M,_=red.run(self.kr,self.trees,self.full,self.names,s,self.width,setup,self.beta,self.rec)
            return np.concatenate([F,M],-1)
    def compare_loads(candidate,reference,P,C,O):
        F,M=candidate[...,:3],candidate[...,3:];f,m=reference[...,:3],reference[...,3:]
        ground=P[:,0].copy();ground[:,2]=O[:,2];arm=C-ground[:,None]
        df,dm=F-f,M-m;dg=dm+np.cross(arm,df);mg=m+np.cross(arm,f)
        norm=lambda x:np.linalg.norm(x.reshape(len(P),-1),axis=1)
        absolute=np.stack([norm(df.sum(1)),norm(dg.sum(1)),norm(df),norm(dm)],axis=1)
        denominator=np.stack([norm(f.sum(1)),norm(mg.sum(1)),norm(f),norm(m)],axis=1)
        return absolute/np.maximum(denominator,1e-12),absolute

    class Pilot(G1WindSACEnv):
        def __init__(self, cfg):
            super().__init__(cfg)
            if self._physics_handles_decimation or self.cfg.decimation!=10 or abs(float(self.physics_dt)-.002)>1e-7:
                raise RuntimeError('Unexpected physics schedule')
            if list(self._robot.body_names)!=list(z['body_names']): raise RuntimeError('Body order mismatch')
            keys=('wind_rho','wind_reference_height_m','wind_shear_exponent','wind_shear_min_height_m','wind_pressure_coefficient','wind_max_force_n')
            if [float(getattr(self.cfg,k)) for k in keys]!=[1.225,10.,.14,.25,1.,0.]:
                raise RuntimeError('Mesh helper uses fixed aerodynamic constants')
            self.pipe=LivePipeline(self.device)
            self.schedule=PilotSchedule(a.wake_hz);self.D=None;self.held=None;self.pending=False;self.k=0
        def install_conditions(self):
            # Identical phase set in every condition, matching the old evaluator's formula.
            self.conditions = condition_table(a.wind_speeds)
            q = torch.tensor(self.conditions, device=self.device, dtype=torch.float32)
            self._fixed_speed, self._fixed_heading, self._fixed_gust, replica = q.unbind(1)
            self._direction_scale=torch.as_tensor(directional_scales(self.conditions,a.longitudinal_scale),device=self.device,dtype=torch.float32)
            self._fixed_phase = 2*math.pi*torch.remainder(replica*0.6180339887498948,1.0)
            theta = torch.deg2rad(self._fixed_heading)
            self._fixed_dir = torch.stack((theta.cos(),theta.sin(),torch.zeros_like(theta)),1)
            self._fixed_time0 = float(self._wind_time)
            if a.wind_mode=='ou':
                self._fixed_trace=torch.as_tensor(prescribed_trace(a.wind_speeds,a.seed,a.steps+1,'ou'),device=self.device,dtype=torch.float32)
            self._set_fixed_wind(self._wind_time)
        def _set_fixed_wind(self, t):
            if a.wind_mode=='ou':
                idx=min(a.steps,max(0,int(round((float(t)-self._fixed_time0)/.02))))
                self.wind_world.copy_(self._fixed_trace[idx])
            else:
                amplitude = 1 + self._fixed_gust*torch.sin(2*math.pi*(t-self._fixed_time0)/8.+self._fixed_phase)
                self.wind_world.copy_(self._fixed_dir*(self._fixed_speed*amplitude)[:,None])
            self._wind_speed.copy_(self._fixed_speed)
            self._gust_world.zero_()
        def _resample(self,ids,immediate=False):
            if hasattr(self,'conditions'): return
            return super()._resample(ids,immediate=immediate)
        def _advance_wind(self):
            if not hasattr(self,'conditions'): return super()._advance_wind()
            self._set_fixed_wind(self._wind_time+self.step_dt)
        def _reset_idx(self,ids):
            result=super()._reset_idx(ids)
            if hasattr(self,'schedule'):
                ids=torch.arange(self.num_envs,device=self.device)[ids] if isinstance(ids,slice) else e.tensor(ids)
                ids=ids.long().flatten()
                if ids.numel():
                    self.schedule.invalidate();self.D=None;self.held=None;self.pending=True
                    stats['reset_batches']+=1;stats['reset_envs']+=ids.numel()
                    self._robot.instantaneous_wrench_composer.reset(env_ids=ids.to(torch.int32))
                    self._forces[ids]=0;self._torques[ids]=0
            return result
        def state(self):
            d=self._robot.data
            p,q,c,v,w=[e.tensor(getattr(d,n)) for n in ('body_link_pos_w','body_link_quat_w','body_com_pos_w','body_com_lin_vel_w','body_com_ang_vel_w')]
            u=effective_wind(e.tensor(self.wind_world),e.tensor(self._gust_world));o=e.tensor(self.scene.env_origins)
            if not all(bool(torch.isfinite(x).all()) for x in (p,q,c,v,w,u,o)) or bool((q.norm(dim=-1)<1e-8).any()): raise RuntimeError('Invalid state')
            return p,e.quat_matrix(q),c,v,w,u,o
        def _apply_wind(self):
            # Initialization follows the original evaluator's legacy fallback;
            # measured rollout starts only after mesh pipeline initialization.
            if not hasattr(self,'schedule'):return super()._apply_wind()
            j=self.schedule.j; op=self.schedule.action(); check=self.k in sampled
            state=self.state() if op!='hold' or check else None
            if self.pending:
                if op!='refresh' or self.D is not None or self.held is not None: raise RuntimeError('Stale reset cache')
                self.pending=False;stats['reset_refreshes']+=1
            if op!='refresh':raise RuntimeError('Fresh 500 Hz pipeline required')
            # Independent environment groups: full resolution near calm, adaptive otherwise.
            # Finish both pressure launches before reusing the depth buffer.
            F=torch.empty_like(state[0]); M=torch.empty_like(F)
            if check: G=torch.empty_like(F); N=torch.empty_like(F)
            for full,ids in resolution_groups(state[5],a.batch_limit):
                prepared=self.pipe.prepare(tuple(x.index_select(0,ids) for x in state))
                fb,mb=self.pipe.pressure(prepared,full=full)
                F.index_copy_(0,ids,fb); M.index_copy_(0,ids,mb)
                stats['full_resolution_env_substeps' if full else 'adaptive_env_substeps']+=ids.numel()
                stats['wake_batch_calls']+=1
                if check:
                    gb,nb=self.pipe.pressure(prepared,full=True)
                    G.index_copy_(0,ids,gb); N.index_copy_(0,ids,nb)
                del prepared
            # Keep pre-intervention wrenches for an independent scaling audit.
            if check:
                raw_candidate=torch.cat((F,M),-1).detach().cpu().numpy().copy()
                raw_reference=torch.cat((G,N),-1).detach().cpu().numpy().copy()
            if a.load_scale!=1.0: raise RuntimeError('Global scale must remain 1 in this experiment')
            if a.longitudinal_scale!=1.0:
                scale=self._direction_scale[:,None,None]
                F.mul_(scale);M.mul_(scale)
                if check: G.mul_(scale);N.mul_(scale)
            stats['refreshes']+=1
            if not bool(torch.isfinite(F).all() and torch.isfinite(M).all()):raise RuntimeError('Invalid wrench')
            if check:
                p,R,c,v,w,u,o=[x.detach().cpu().numpy().astype(np.float64) for x in state]
                candidate=torch.cat((F,M),-1).detach().cpu().numpy().astype(np.float64)
                reference=torch.cat((G,N),-1).detach().cpu().numpy().astype(np.float64)
                rel,ab=compare_loads(candidate,reference,p,c,o);power=np.sum(candidate[...,:3]*v+candidate[...,3:]*w,axis=(1,2));calm=np.linalg.norm(u,axis=1)==0
                if not np.isfinite(rel).all():raise RuntimeError('Nonfinite comparison')
                samples.append(dict(step=self.k,substep=j,P=p,R=R,C=c,V=v,W=w,U=u,O=o,candidate=candidate,reference=reference,relative=rel,absolute=ab,power=power,unscaled_candidate=raw_candidate,unscaled_reference=raw_reference))
                stats['temporal'].append(dict(step=self.k,substep=j,max_relative=rel.max(0).tolist(),max_absolute=ab.max(0).tolist(),calm_count=int(calm.sum()),calm_pass_count=int(np.sum(power[calm]<=1e-9))))
                if j==0 and self.k in (0,500,1000):
                    cpu=self.pipe.cpu_reference(state)[None]*float(self._direction_scale[0].item());err,abs_err=compare_loads(reference[:1],cpu,p[:1],c[:1],o[:1]);ce,ca=compare_loads(candidate[:1],cpu,p[:1],c[:1],o[:1]);cpu_checks.append(dict(step=self.k,substep=j,env=0,cpu=cpu[0].tolist(),gpu_full_relative=err[0].tolist(),gpu_adaptive_relative=ce[0].tolist()))
            self._forces.copy_(F);self._torques.copy_(M)
            composer=self._robot.instantaneous_wrench_composer
            composer.set_forces_and_torques_index(forces=self._forces.contiguous(),torques=self._torques.contiguous(),positions=None,is_global=True)
            stats['writes']+=1
            if check:
                wp.synchronize_device(str(self.device))
                def buf(n):
                    x=e.tensor(getattr(composer,n));x=x if isinstance(x,torch.Tensor) else wp.to_torch(x)
                    return x.reshape_as(F)
                row=dict(step=self.k,substep=j,force_error_n=float((buf('_global_force_at_com_w')-F).abs().max()),moment_error_nm=float((buf('_global_torque_w')-M).abs().max()),other_error=max(float(buf(n).abs().max()) for n in ('_global_force_w','_local_force_b','_local_torque_b')))
                if not all(math.isfinite(row[n]) and row[n]<=1e-5 for n in ('force_error_n','moment_error_nm','other_error')): raise RuntimeError('Composer input mismatch '+str(row))
                stats['composer'].append(row)
        def step(self,action):
            self.schedule.begin();torch.cuda.synchronize(self.device);t=time.perf_counter()
            out=super().step(action);torch.cuda.synchronize(self.device);self.schedule.end()
            if self.k>=50 and self.k not in sampled:times.append((time.perf_counter()-t)*1000)
            self.k+=1;return out
    video_dir = None
    if a.video:
        from g1_wind_sac_14.recording import configure_video, follow_robot_camera
        video_dir = a.output.parent / (a.output.stem + '_videos')
        video_dir.mkdir(exist_ok=False)
        configure_video(cfg, output_dir=video_dir, video_length=a.steps,
                        video_interval=0, headless=True, fps=50,
                        filename_prefix='adaptive_live')
    env=Pilot(cfg)
    try:
        env.capture_eval_telemetry=True
        raw,_=env.reset()
        env.install_conditions()
        if not saved['training_args'].get('straight_heading',False): raise RuntimeError('Checkpoint lacks straight-heading mode')
        if a.controller=='cascade':
            enable_longitudinal_feedback(env,.5,kp=a.pi_kp,ki=a.pi_ki,tau=.4,max_correction=.35,slew_rate=.30,settle_s=.5)
        elif a.controller=='no_pi':
            enable_path_tracking(env,.5)
        # no_path retains heading; actor_only disables heading too.
        initial_state={}
        for key in ('root_pos_w','root_link_quat_w','root_lin_vel_b','root_ang_vel_b','joint_pos','joint_vel'):
            try: initial_state['initial_'+key]=e.tensor(getattr(env._robot.data,key)).detach().cpu().numpy().copy()
            except (AttributeError,TypeError) as exc: print('[INITIAL STATE UNAVAILABLE]',key,str(exc),flush=True)
        runtime_export={'note':'Evaluation config; inherited reward/observation terms and actual controller mode. Training-only reward shaping is in archived train_sac.py.', 'training_args':saved['training_args'],'sac_cfg':saved['sac_cfg'],'scoring_settings':scoring_settings}
        try: runtime_export['environment_cfg']=cfg.to_dict()
        except Exception as exc: runtime_export['cfg_export_error']=repr(exc)
        for manager in ('observation_manager','action_manager','reward_manager','termination_manager','event_manager','command_manager'):
            try: runtime_export[manager]=str(getattr(env,manager))
            except Exception as exc: runtime_export[manager+'_error']=repr(exc)
        try:
            mass=e.tensor(env._robot.data.default_mass).detach().cpu().numpy()
            runtime_export['default_mass_kg']=mass.sum(axis=-1).tolist()
        except Exception as exc: runtime_export['runtime_mass_unavailable']=repr(exc)
        runtime_export['body_names']=list(env._robot.body_names);runtime_export['joint_names']=list(env._robot.joint_names)
        try: config_text=json.dumps(runtime_export,default=str,indent=2)
        except (TypeError,ValueError) as exc:
            runtime_export['environment_cfg']=str(runtime_export.get('environment_cfg'));runtime_export['serialization_warning']=repr(exc);config_text=json.dumps(runtime_export,default=str,indent=2)
        (a.output.parent/'runtime_configuration.json').write_text(config_text)
        initial=(e.tensor(env._robot.data.root_pos_w)-e.tensor(env.scene.env_origins)).detach().cpu().numpy().copy()
        raw=env.observation_manager.compute()
        if raw['policy'].shape!=(a.num_envs,84) or env.action_manager.total_action_dim!=14:raise RuntimeError('Unexpected observation/action contract')
        hist=ObservationHistory(raw['policy'],4);obs=hist.flattened()
        actor=DirectActor(336,14).to(env.device).eval();actor.load_state_dict(saved['agent']['actor'],strict=True)
        actor.requires_grad_(False)
        device=torch.device(env.device);torch.cuda.reset_peak_memory_stats(device)
        free_before,total=torch.cuda.mem_get_info(device)
        with torch.no_grad():
            for k in range(a.steps):
                stats['gust_nonzero_control_steps']+=int(bool(((env.wind_world.norm(dim=-1)-env._fixed_speed).abs()>1e-5).any()))
                stats['calm_env_steps']+=int((env._wind_speed==0).sum())
                command_used=e.tensor(env.command_manager.get_command('base_velocity')).detach().cpu().numpy().copy()
                pi_data={}
                if a.controller=='cascade':
                    pi=env._path_controller
                    pi_data={'pi_reference_vx':pi.reference_vx.detach().cpu().numpy().copy(),'pi_saturated':pi.saturated.detach().cpu().numpy().copy(),'pi_active':pi.active.detach().cpu().numpy().copy()}
                action=actor(obs,deterministic=True)
                if not bool(torch.isfinite(action).all()):raise RuntimeError('Nonfinite action')
                if a.video:
                    follow_robot_camera(env, env_index=0)
                nxt,rew,term,trunc,extra=env.step(action);fall,timeout,done=exclusive_outcomes(term,trunc)
                stats['falls']+=int(fall.sum());stats['timeouts']+=int(timeout.sum())
                t=extra['wind_eval_telemetry'];stats['crossing_steps']+=int(((t['foot_separation_m']<0)|(t['knee_separation_m']<0)).sum())
                locomotion.append({**{key:e.tensor(t[key]).detach().cpu().numpy().copy() for key in ('root_pos_local_m','root_lin_vel_b_mps','root_yaw_rad','wind_reference_world_mps','lean_deg','foot_separation_m','knee_separation_m','wind_target_mps','wind_torso_world_mps','wind_net_force_world_n')}, 'fall':fall.detach().cpu().numpy().copy(),'timeout':timeout.detach().cpu().numpy().copy(),'reward':rew.detach().cpu().numpy().copy(),'command_used':command_used,'action':action.detach().cpu().numpy().copy(),**pi_data})
                final=extra['final_obs']['policy'] if bool(done.any()) else None
                _,obs=hist.advance(nxt['policy'],done,final)
                if not bool(torch.isfinite(obs).all() and torch.isfinite(rew).all()):raise RuntimeError('Nonfinite observation or reward')
                if (k+1)%100==0:print(f"[PILOT] step={k+1} falls={stats['falls']} timeouts={stats['timeouts']} refreshes={stats['refreshes']} writes={stats['writes']}",flush=True)
        refreshes_per_control=a.wake_hz//50
        expected_counts=dict(refreshes=refreshes_per_control*a.steps,pressure_only=(10-refreshes_per_control)*a.steps,holds=0,writes=10*a.steps)
        if any(stats[k]!=v for k,v in expected_counts.items()):raise RuntimeError('Schedule count mismatch')
        if stats['reset_batches']!=stats['reset_refreshes']+int(env.pending):raise RuntimeError('Reset invalidation count mismatch')
        if len(stats['temporal'])!=10*len(sampled) or len(stats['composer'])!=10*len(sampled):raise RuntimeError('Missing sampled checks')
        if stats['full_resolution_env_substeps']+stats['adaptive_env_substeps']!=a.num_envs*a.steps*10:raise RuntimeError('Resolution coverage mismatch')
        if stats['gust_nonzero_control_steps']==0:raise RuntimeError('Prescribed gust path never exercised')
        free_after,_=torch.cuda.mem_get_info(device)
        result=dict(note='Step 67.3 matched-condition candidate checkpoint first-episode screen. Frozen 14-DoF SAC actor with evaluation-only longitudinal PI and path tracking. 500 Hz verified v2 aerodynamic pipeline. No physical calibration.',settings=vars(a),hashes=hashes,counts=stats,expected_counts=expected_counts,max_grid=env.pipe.max_grid,mean_control_ms=statistics.mean(times),p95_control_ms=float(np.percentile(times,95)),torch_peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,torch_peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20,device_total_mib=total/2**20,device_free_before_mib=free_before/2**20,device_free_after_mib=free_after/2**20,pass_structural=True,reset_exercised=stats['reset_refreshes']>0,calm_exercised=stats['calm_env_steps']>0)
        arrays={k:np.asarray([r[k] for r in samples]) for k in samples[0]}
        rel=arrays['relative'];calm=np.linalg.norm(arrays['U'],axis=-1)==0;pw=arrays['power']
        result.update(max_reference_relative=rel.max(axis=(0,1)).tolist(),max_reference_absolute=arrays['absolute'].max(axis=(0,1)).tolist(),reference_count=int(rel.shape[0]*rel.shape[1]),reference_pass_count=int(np.sum(rel.max(-1)<=.05)),calm_sample_count=int(calm.sum()),calm_sample_pass_count=int(np.sum(pw[calm]<=1e-9)),cpu_checks=cpu_checks,samples_total=139264,reference_samples_total=540672,training_approved=False)
        result['live_numerical_pass']=bool(np.all(rel<=.05) and np.all(pw[calm]<=1e-9) and all(max(r['gpu_full_relative'])<=.01 and max(r['gpu_adaptive_relative'])<=.05 for r in cpu_checks))
        arrays.update({'control_'+k:np.asarray([r[k] for r in locomotion]) for k in locomotion[0]})
        arrays.update(initial_state)
        arrays['initial_root_pos_local_m']=initial
        arrays['conditions']=np.asarray(env.conditions,dtype=np.float64)
        rows,groups=score_rollouts(arrays,scoring_settings,a.wind_speeds,a.wind_mode,a.seed)
        result['scoring_settings']=scoring_settings
        result['scoring_checkpoint_sha256']=hashes['checkpoint']
        result['evaluated_checkpoint_sha256']=hashes['candidate_checkpoint']
        result['evaluated_checkpoint']=str(paths['candidate_checkpoint'])
        result['rollouts']=rows;result['conditions']=groups
        result['strict_success_count']=sum(r['strict_success'] for r in rows)
        result['screen_pass']=bool(result['live_numerical_pass'] and all(g['condition_pass'] for g in groups) and result['strict_success_count']/a.num_envs>=.95)
        result['controller_note']='Frozen direct SAC; mode='+a.controller+'; mission target 0.5 m/s; heading/path used in training, PI evaluation-only.'
        result['wind_mode']=a.wind_mode;result['load_scale']=a.load_scale
        result['shielding_beta']=env.pipe.beta
        result['wake_recovery']=env.pipe.rec
        result['same_link_visibility']=True
        arrays['shielding_beta']=np.asarray(env.pipe.beta,dtype=np.float64)
        arrays['direction_scale']=env._direction_scale.detach().cpu().numpy().copy()
        result['longitudinal_scale']=a.longitudinal_scale
        result['longitudinal_pi_settings'] = dict(kp=a.pi_kp,ki=a.pi_ki,tau=.4,max_correction=.35,slew_rate=.30,settle_s=.5) if a.controller=='cascade' else None
        result['direction_scale']=arrays['direction_scale'].tolist()
        result['note']='Step 79 experimental PI authority test; frozen SAC; extrapolation beyond training command range; no physical calibration or promotion.'
        result['pi_authority_diagnostic']=[]
        if a.controller=='cascade':
            q=arrays['conditions']; active=arrays['control_pi_active'].reshape(a.steps,a.num_envs).astype(bool)
            sat=arrays['control_pi_saturated'].reshape(a.steps,a.num_envs).astype(bool)
            ref=arrays['control_pi_reference_vx'].reshape(a.steps,a.num_envs)
            cmd=arrays['control_command_used'][:,:,0]
            assert np.isfinite(ref).all() and np.isfinite(cmd).all()
            assert np.max(np.abs(ref-.5))<=.350001
            for speed,heading in sorted(set(tuple(x[:2]) for x in q)):
                m=active & ((q[:,0]==speed)&(q[:,1]==heading))[None,:]
                assert m.any()
                result['pi_authority_diagnostic'].append(dict(wind_mps=float(speed),heading_deg=float(heading),active_samples=int(m.sum()),saturation_pct=float(100*sat[m].mean()),reference_mean_mps=float(ref[m].mean()),reference_min_mps=float(ref[m].min()),reference_max_mps=float(ref[m].max()),command_mean_mps=float(cmd[m].mean()),command_outside_training_range_pct=float(100*((cmd[m]<.25)|(cmd[m]>.75)).mean())))
        if not all(np.isfinite(v).all() for v in arrays.values()):raise RuntimeError('Nonfinite saved arrays')
        with a.output.with_suffix('.npz').open('xb') as f:np.savez_compressed(f,**arrays)
        result['npz_sha256']=digest(a.output.with_suffix('.npz'))
        result['video_requested']=a.video
        result['video_dir']=str(video_dir) if video_dir is not None else None
        result['video_env_index']=0 if a.video else None
        result['video_fps']=50 if a.video else None
        result['timing_includes_rendering']=a.video
        result['pressure_hz']=500
        result['wake_hz']=a.wake_hz
        result['pilot_sha256']=pilot_hash
        result['low_wind_full_threshold_mps']=2.0
        result['depth_buffer_capacity_bytes']=env.pipe.depth_capacity*4
        result['depth_buffer_allocations']=env.pipe.depth_allocations
        if digest(Path(__file__))!=pilot_hash:raise RuntimeError('Pilot source changed during run')
        result['timed_control_steps']=len(times)
        result['control_steps_per_s']=1000/statistics.mean(times)
        result['environment_transitions_per_s']=a.num_envs*result['control_steps_per_s']
        if hashes!={k:digest(v) for k,v in paths.items()} or any(digest(root/n)!=sh for n,sh in TRAINING_SHA.items()):raise RuntimeError('Input changed during pilot')
        with a.output.open('x') as f:json.dump(result,f,indent=2,default=str,allow_nan=False)
        import csv
        with a.output.with_name(a.output.stem+'_rollouts.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        with a.output.with_name(a.output.stem+'_conditions.csv').open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(groups[0]));writer.writeheader();writer.writerows(groups)
        print(json.dumps({k:v for k,v in result.items() if k not in ('counts','hashes','settings')},indent=2),flush=True)
    finally:env.close()
    if a.video:
        videos=sorted(p for p in video_dir.rglob('*.mp4') if p.stat().st_size > 0)
        if not videos:
            raise RuntimeError('Simulation JSON saved, but no nonempty MP4 found in '+str(video_dir))
        for v in videos: print('[VIDEO]', v, 'bytes=', v.stat().st_size, flush=True)

# Populated from the verified archive, not guessed at runtime.
PIPELINE_SHA = 'd5afe48187c7d77ff6d70bc34822f76484a0cd212514718ab2c1b1140d8139e7'
TRAINING_SHA = {'evaluate_sac.py': 'c40e039e6eb4a28cd8ae52775d3cc10ac969c118bb7c053eafb9176864b73342', 'g1_wind_sac_14/__init__.py': '534a4935d670ba5bd9a2a159a575c8977d9e846ca4faba3d8ab93b542c6d60cf', 'g1_wind_sac_14/aerodynamics.py': '42eeb891031a1a4b06e91fa287dd9d8265d784be4bc5f056ff824c1d494a57b0', 'g1_wind_sac_14/audit.py': '2e1cfef3fac4bb6ac1c218d767539e6abf6d6276549dfbe160e66684ae287fb6', 'g1_wind_sac_14/cfg.py': 'b754ad1dc650aaa59628904ad918035db0b6a0c56984dd51c9079c6088038b60', 'g1_wind_sac_14/env.py': '26849446f92c47dcb70546dea69576cde0adcd0b1ec718c70b2dfdfcf122b41b', 'g1_wind_sac_14/history.py': '2f193218182ba50e00f577c938b54e1c78e24fe54fa7f18b2aa7463c9e42ed9f', 'g1_wind_sac_14/leg_collision.py': 'b7d031a5b53f519a4cad2eb350e1865d4b4962e2018e25a2e22981b96c98f20d', 'g1_wind_sac_14/locomotion.py': '5af47f941f81d6083929440f96bb313461f23daff787eda5a365a22e37c7e9dc', 'g1_wind_sac_14/recording.py': 'da040ce6239d976116526dca210fed0f1f24c04d63b81ffd1c333d98deda48f3', 'g1_wind_sac_14/robot_contract.py': '972ecac8384face5136a2e7eef2bfd1e2c6746b1d7f84f5771ea2a1a7ad403db', 'g1_wind_sac_14/sac.py': '108640b6d66f8efd8c911785e1c347f56bfa2e17cbe5f97f00513e412fe7eb79', 'g1_wind_sac_14/schedules.py': '265d8f8e96ecf2b60dfe9946d7f12f680336c1cf1b89e5b6821d88d4c79c375f', 'g1_wind_sac_14/storms.py': 'ffa309a4d590d5afd4d84e6a00f6ac10a1266c826ffd67048d422b8104b94f55', 'g1_wind_sac_14/usd_leg_collision.py': 'dffaff284b32106db4e8018793f52453822469bdaae528a43eab68cd93c18b15', 'g1_wind_sac_14/wind_math.py': '8dfd4c540b79bd61fc709c868b10830d4cc320f4e0dde41fea30962836ba3af3', 'train_sac.py': 'c1978daf5e31b2dbddd4ffc24c28182ec744032ef47b63f63fa8239fa606671c'}



# --- Overnight orchestration (standard library + NumPy; each CUDA screen in a fresh child) ---
import csv
import fcntl
import os
import shutil
import subprocess
from dataclasses import dataclass, asdict

POLICIES = {
    'inc4254': ('runs/pure_sac/wind/20261201_110810_558926/sac_4254.pt', '5c1e677c9cac856871e35f6ea3ffc5c0527d185818dc957884b1c0c0e01df47e'),
    's4096': ('runs/pure_sac/wind/20261202_170801_561218/sac_4096.pt', '6133156c370f8ef4edf7565a3181d18c633c7b50b973cad124cc9580658b2cf3'),
    's6144': ('runs/pure_sac/wind/20261202_170801_561218/sac_6144.pt', '569eb27e8552b9514ccccb8339cf84d1327c9b522ceb7ba40315dacf20da98d6'),
}
GAINS = {'off': (0.,0.), 'quarter':(.125,.0625), 'half':(.25,.125), 'threequarter':(.375,.1875), 'full':(.5,.25), 'low_p':(.25,.25), 'low_i':(.5,.125)}
SELECT_SEEDS=(90,94)
HOLDOUT_SEEDS=(95,96,97,98)
LADDER_SEEDS=(99,100,101)
EXT_SEEDS=tuple(range(102,110))
MAX_SCREENS=138

@dataclass(frozen=True)
class Job:
    policy: str
    gain: str
    seed: int
    low: float
    high: float
    mode: str='sinusoid'
    scale: float=1.35
    @property
    def key(self):
        return f'{self.policy}_{self.gain}_s{self.seed}_{self.low:g}-{self.high:g}_{self.mode}_L{self.scale:g}'


def atomic_json(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def selection_jobs():
    # Interleave policies and gains so an interruption does not bias all results to one policy.
    return [Job(p,g,s,30,36) for s in SELECT_SEEDS for g in GAINS for p in POLICIES]


def tally(rows):
    longitudinal=[r for r in rows if r['heading_deg'] in (0.,180.)]
    crosswind=[r for r in rows if r['heading_deg'] in (90.,270.)]
    assert len(rows)==64 and len(longitudinal)==len(crosswind)==32
    return dict(strict=sum(r['strict_success'] for r in rows),long=sum(r['strict_success'] for r in longitudinal),cross=sum(r['strict_success'] for r in crosswind),falls=sum(r['fall'] for r in rows),crossing=sum(r['crossing_steps'] for r in rows),survived=sum(r['survived_horizon'] for r in rows),rmse=statistics.mean(r['rmse_mps'] for r in rows),long_rmse=statistics.mean(r['rmse_mps'] for r in longitudinal))


def safety(r):
    return r['falls']==0 and r['crossing']==0 and r['survived']==64


def eligible(r):
    return safety(r) and r['long']>=30 and r['cross']==32


def rank(rs):
    # Strict zero-fall/zero-crossing eligibility takes precedence; then safety and tracking.
    return (not all(eligible(r) for r in rs),sum(r['falls'] for r in rs),sum(r['crossing'] for r in rs),-sum(r['strict'] for r in rs),statistics.mean(r['long_rmse'] for r in rs))


def choose_finalists(records):
    return {p:min(GAINS,key=lambda g:rank([records[Job(p,g,s,30,36).key] for s in SELECT_SEEDS])) for p in POLICIES}


def audit_screen(path, job, source_sha, require_video=True):
    import numpy as np
    d=json.loads(path.read_text()); zpath=path.with_suffix('.npz')
    assert d['pilot_sha256']==source_sha and d['npz_sha256']==digest(zpath)
    assert d['evaluated_checkpoint_sha256']==POLICIES[job.policy][1]
    settings=d['settings']; kp,ki=GAINS[job.gain]; controller='no_pi' if job.gain=='off' else 'cascade'
    assert settings['seed']==job.seed and settings['wind_speeds']==[job.low,job.high] and settings['wind_mode']==job.mode
    assert settings['longitudinal_scale']==job.scale and settings['controller']==controller
    assert settings['pi_kp']==kp and settings['pi_ki']==ki
    assert settings['num_envs']==64 and settings['steps']==1000 and settings['wake_hz']==500
    assert settings['video']==require_video
    if controller=='cascade':
        assert d['longitudinal_pi_settings']==dict(kp=kp,ki=ki,tau=.4,max_correction=.25,slew_rate=.30,settle_s=.5)
    else: assert d['longitudinal_pi_settings'] is None
    assert d['pass_structural'] and d['live_numerical_pass'] and d['reference_count']==d['reference_pass_count']==8960
    assert d['counts']['refreshes']==d['counts']['writes']==10000
    assert d['counts']['holds']==0 and d['counts']['pressure_only']==0
    with np.load(zpath,allow_pickle=False) as a:
        rows,groups=score_rollouts(a,d['scoring_settings'],(job.low,job.high),job.mode,job.seed)
        assert rows==d['rollouts'] and groups==d['conditions']
        assert d['strict_success_count']==sum(r['strict_success'] for r in rows)
        assert d['screen_pass']==(all(g['condition_pass'] for g in groups) and d['strict_success_count']/64>=.95)
        P,C,O=a['P'],a['C'],a['O']; candidate,ref=a['candidate'],a['reference']; F,M=candidate[...,:3],candidate[...,3:]; f,m=ref[...,:3],ref[...,3:]
        ground=P[:,:,0].copy();ground[:,:,2]=O[:,:,2];arm=C-ground[:,:,None]
        df,dm=F-f,M-m; dg=dm+np.cross(arm,df);mg=m+np.cross(arm,f)
        norm=lambda x:np.linalg.norm(x.reshape(140,64,-1),axis=-1)
        ab=np.stack((norm(df.sum(2)),norm(dg.sum(2)),norm(df),norm(dm)),axis=-1)
        den=np.stack((norm(f.sum(2)),norm(mg.sum(2)),norm(f),norm(m)),axis=-1)
        rel=ab/np.maximum(den,1e-12)
        assert rel.shape==(140,64,4) and np.isfinite(rel).all() and np.max(rel)<=.05
        assert np.allclose(rel,a['relative'],rtol=1e-12,atol=1e-12) and np.allclose(ab,a['absolute'],rtol=1e-12,atol=1e-12)
        assert np.allclose(rel.max(axis=(0,1)),d['max_reference_relative'],rtol=1e-12,atol=1e-12)
        scale=directional_scales(a['conditions'],job.scale)
        assert np.array_equal(scale,a['direction_scale'])
        for key,raw in [('candidate','unscaled_candidate'),('reference','unscaled_reference')]:
            assert np.array_equal(a[key],(a[raw]*scale[None,:,None,None]).astype(np.float64))
        power=np.sum(F*a['V']+M*a['W'],axis=(2,3))
        assert np.allclose(power,a['power'],rtol=1e-12,atol=1e-12)
        calm=np.linalg.norm(a['U'],axis=-1)==0
        assert np.all(power[calm]<=1e-9)
        assert int(calm.sum())==d['calm_sample_count']==d['calm_sample_pass_count']
        assert np.isfinite(a['control_action']).all() and np.max(np.abs(a['control_action']))<=1.000001
        if controller=='cascade':
            assert a['control_pi_active'].any() and np.isfinite(a['control_pi_reference_vx']).all()
            assert np.max(np.abs(a['control_pi_reference_vx']-.5))<=.250001
        else: assert not any(k.startswith('control_pi_') for k in a.files)
        initial_keys=['initial_root_pos_w','initial_root_link_quat_w','initial_root_lin_vel_b','initial_root_ang_vel_b','initial_joint_pos','initial_joint_vel','initial_root_pos_local_m']
        def array_hash(keys):
            h=hashlib.sha256()
            for k in keys:
                x=np.ascontiguousarray(a[k]);h.update(k.encode());h.update(str(x.dtype).encode());h.update(str(x.shape).encode());h.update(x.tobytes())
            return h.hexdigest()
        init_hash=array_hash(initial_keys); wind_hash=array_hash(['conditions','control_wind_reference_world_mps'])
        peak_ref=float(np.linalg.norm(a['control_wind_reference_world_mps'],axis=-1).max());peak_torso=float(np.linalg.norm(a['control_wind_torso_world_mps'],axis=-1).max());peak_force=float(np.linalg.norm(a['control_wind_net_force_world_n'],axis=-1).max())
    for suffix,expected in [('_rollouts.csv',rows),('_conditions.csv',groups)]:
        with path.with_name(path.stem+suffix).open(newline='') as f: actual=list(csv.DictReader(f))
        assert len(actual)==len(expected)
        for ar,er in zip(actual,expected):
            assert ar=={k:str(v) for k,v in er.items()}
    if require_video:
        videos=list(path.parent.glob(path.stem+'_videos/**/*.mp4'))
        assert any(v.stat().st_size>0 for v in videos)
    return dict(**asdict(job),**tally(rows),full_gate=d['screen_pass'],json_sha=digest(path),npz_sha=d['npz_sha256'],initial_hash=init_hash,wind_hash=wind_hash,peak_ref=peak_ref,peak_torso=peak_torso,peak_force=peak_force,max_error=float(rel.max()),mean_control_ms=d['mean_control_ms'])


class BudgetStop(Exception): pass

class Campaign:
    def __init__(self,args):
        self.a=args;self.out=args.output.resolve();self.out.mkdir(parents=True,exist_ok=True)
        self.source=Path(__file__).resolve();self.sha=digest(self.source)
        self.lock=(self.out/'.lock').open('a');fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.state_path=self.out/'state.json'; self.start=time.monotonic(); self.deadline=self.start+args.hours*3600
        identity=dict(version='74.3-v1',source_sha=self.sha,root=str(args.root.resolve()),scripts=str(args.scripts.resolve()),video=not args.no_video,policies={k:list(v) for k,v in POLICIES.items()},gains={k:list(v) for k,v in GAINS.items()})
        if self.state_path.exists():
            self.state=json.loads(self.state_path.read_text());assert self.state['identity']==identity,'Source/config differs; use a new output directory'
        else:
            self.state=dict(identity=identity,records={},finalists={},ladder={},status='created')
        self.records=self.state['records'];self.match={}
        for k,r in self.records.items():
            p=self.out/r['path'];assert p.is_file() and digest(p)==r['json_sha'] and digest(p.with_suffix('.npz'))==r['npz_sha'],f'Completed data changed: {k}'
            for suffix in ('_rollouts.csv','_conditions.csv'):
                assert digest(p.with_name(p.stem+suffix))==r['sidecar_sha'][suffix],f'Completed CSV changed: {k}'
            if not args.no_video: assert any(v.stat().st_size>0 for v in p.parent.glob(p.stem+'_videos/**/*.mp4'))
            self.match_check(r)
        self.save()
    def match_check(self,r):
        key=(r['seed'],r['low'],r['high'],r['mode']); value=(r['initial_hash'],r['wind_hash'])
        assert self.match.setdefault(key,value)==value,f'Unmatched initial state or prescribed wind: {key}'
    def save(self):
        atomic_json(self.state_path,self.state)
        if self.records:
            grouped={}
            for r in self.records.values():
                k=(r['phase'],r['policy'],r['gain'],r['low'],r['high'],r['mode'],r['scale'])
                grouped.setdefault(k,[]).append(r)
            aggregates=[]
            for k,rr in grouped.items():
                phase,policy,gain,low,high,mode,scale=k
                aggregates.append(dict(phase=phase,policy=policy,gain=gain,low=low,high=high,mode=mode,scale=scale,seeds=sorted(r['seed'] for r in rr),screens=len(rr),strict=sum(r['strict'] for r in rr),rollouts=64*len(rr),falls=sum(r['falls'] for r in rr),crossing=sum(r['crossing'] for r in rr),full_gate_screens=sum(r['full_gate'] for r in rr),eligible_screens=sum(eligible(r) for r in rr)))
            atomic_json(self.out/'aggregate.json',dict(status=self.state['status'],finalists=self.state['finalists'],scaled_holdout_eligible=self.state.get('scaled_holdout_eligible',{}),nominal_ladder=self.state['ladder'],groups=aggregates,promotion='None; review all fresh-seed evidence before promotion.'))
        if self.records:
            keys=['phase','policy','gain','seed','low','high','mode','scale','strict','long','cross','falls','crossing','survived','rmse','long_rmse','full_gate','peak_ref','peak_torso','peak_force','max_error','mean_control_ms','wall_seconds','path']
            tmp=self.out/'summary.csv.tmp'
            with tmp.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(self.records.values())
            os.replace(tmp,self.out/'summary.csv')
    def command(self,j,path,preflight=False):
        kp,ki=GAINS[j.gain]; rel,sha=POLICIES[j.policy]
        cmd=[sys.executable,str(self.source),'--worker','--root',str(self.a.root.resolve()),'--scripts',str(self.a.scripts.resolve()),'--checkpoint',str(self.a.root.resolve()/rel),'--checkpoint-sha256',sha,'--seed',str(j.seed),'--wind-speeds',str(j.low),str(j.high),'--longitudinal-scale',str(j.scale),'--wind-mode',j.mode,'--controller','no_pi' if j.gain=='off' else 'cascade','--pi-kp',str(kp),'--pi-ki',str(ki),'--output',str(path)]
        if not self.a.no_video:cmd+=['--video']
        if preflight:cmd+=['--preflight']
        return cmd
    def preflight(self):
        # Live evaluator input hashes and CLI combinations, before the first GPU screen.
        for p in POLICIES:
            for g in ('off','half'):
                j=Job(p,g,95,30,36,'ou',1.35); cmd=self.command(j,self.out/'unused_preflight.json',True)
                with (self.out/f'preflight_{p}_{g}.log').open('w') as log: subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    def run(self,j,phase):
        if j.key in self.records:return self.records[j.key]
        recent=[r['wall_seconds'] for r in list(self.records.values())[-8:]]
        estimate=max(540,1.25*max(recent,default=0))
        if time.monotonic()+estimate>self.deadline: raise BudgetStop('Time budget: no new screen launched; resume to continue.')
        if shutil.disk_usage(self.out).free<3*2**30: raise BudgetStop('Less than 3 GiB disk free; resume after freeing space.')
        jobdir=self.out/'screens'/j.key;jobdir.mkdir(parents=True,exist_ok=True)
        attempt=1
        while (jobdir/f'attempt_{attempt:03d}').exists(): attempt+=1
        folder=jobdir/f'attempt_{attempt:03d}';folder.mkdir();path=folder/'result.json';logpath=folder/'run.log'
        self.state.update(status='running',active=dict(job=asdict(j),phase=phase,log=str(logpath),attempt=attempt));self.save()
        print(f'[{len(self.records)+1}/{MAX_SCREENS} max] {phase}: {j.key} | {max(0,(self.deadline-time.monotonic())/3600):.2f} h budget left\n  log: {logpath}',flush=True)
        t=time.monotonic()
        with logpath.open('w') as log:
            proc=subprocess.Popen(self.command(j,path),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try: code=proc.wait()
            except KeyboardInterrupt:
                import signal
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                raise
        if code:raise RuntimeError(f'Evaluator exited {code}; see {logpath}')
        r=audit_screen(path,j,self.sha,not self.a.no_video);self.match_check(r)
        r.update(path=str(path.relative_to(self.out)),phase=phase,wall_seconds=time.monotonic()-t,sidecar_sha={s:digest(path.with_name(path.stem+s)) for s in ('_rollouts.csv','_conditions.csv')})
        self.records[j.key]=r;self.state['active']=None;self.save()
        print(f'  COMPLETE: strict={r["strict"]}/64 falls={r["falls"]} crossings={r["crossing"]} numerical={r["max_error"]*100:.3f}% wall={r["wall_seconds"]/60:.1f} min',flush=True)
        return r
    def bundle(self):
        # Keep raw NPZ and videos in place. Include metadata/logs/CSV and exact source for review.
        dest=self.out/'G1_overnight_74_3_review.zip';tmp=self.out/'G1_overnight_74_3_review.zip.tmp'
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            z.write(self.source,'source/'+self.source.name)
            for p in sorted(self.out.rglob('*')):
                if p.is_file() and p.suffix in ('.json','.csv','.log') and not p.name.endswith('.tmp'):
                    z.write(p,p.relative_to(self.out))
        with zipfile.ZipFile(tmp) as z: assert z.testzip() is None
        os.replace(tmp,dest);print('Review archive:',dest,flush=True)
    def execute(self):
        self.state.update(status='preflight',error=None);self.save();self.preflight()
        for j in selection_jobs():self.run(j,'selection')
        finalists=choose_finalists(self.records);self.state['finalists']=finalists;self.save();print('Frozen finalists:',finalists,flush=True)
        # Matched fresh holdouts: four seeds, two waveforms, fixed stress. No retuning.
        for seed in HOLDOUT_SEEDS:
            for mode in ('sinusoid','ou'):
                for p,g in finalists.items():self.run(Job(p,g,seed,30,36,mode),'holdout')
        # Fresh-seed reference endpoints (deduplicated when already evaluated).
        for seed in HOLDOUT_SEEDS[:2]:
            for g in ('off','full'):
                for p in POLICIES:self.run(Job(p,g,seed,30,36),'matched_control')
        self.state['scaled_holdout_eligible']={p:all(eligible(self.records[Job(p,g,s,30,36,m).key]) for s in HOLDOUT_SEEDS for m in ('sinusoid','ou')) for p,g in finalists.items()};self.save()
        # Nominal ladder is separate from the 1.35x uncertainty test. 0/20 regression first.
        # Each stage requires the unchanged full gate and zero falls/crossings on all 3 seeds.
        # If a rung fails, use remaining stages to characterize lower conditions, not higher winds.
        stages=[(0,20),(34,36),(38,40),(42,43)]
        last={p:None for p in POLICIES}; blocked={p:False for p in POLICIES}; failed_pair={p:None for p in POLICIES}
        for i,(lo,hi) in enumerate(stages):
            for p,g in finalists.items():
                if blocked[p]:
                    # Distinct fallback conditions at/below the last established nominal limit.
                    # Probe a lower bracket than the first failed rung, or confirm the prior passed bracket.
                    failed_hi=failed_pair[p][1]
                    pair={20:(0,10),36:(28,32),40:(34,36),43:(38,40)}[failed_hi]
                    mode='ou' if i%2 else 'sinusoid'
                    # Separate seed sets avoid duplicated fallback screens.
                    ss=tuple(s+200+10*i for s in LADDER_SEEDS)
                    rr=[self.run(Job(p,g,s,*pair,mode,1.),'lower_wind_diagnostic') for s in ss]
                    self.state['ladder'][f'{p}:{i}']=dict(pair=pair,mode=mode,escalation=False,passed=all(safety(r) and r['full_gate'] for r in rr));self.save();continue
                rr=[self.run(Job(p,g,s,lo,hi,'sinusoid',1.),'nominal_ladder') for s in LADDER_SEEDS]
                passed=all(safety(r) and r['full_gate'] for r in rr)
                self.state['ladder'][f'{p}:{i}']=dict(pair=[lo,hi],mode='sinusoid',escalation=True,passed=passed)
                if passed:last[p]=(lo,hi)
                else:blocked[p]=True;failed_pair[p]=(lo,hi)
                self.save()
        # Independent extra seeds: confirm highest fully passing nominal pair (or calm/low diagnostic).
        for seed in EXT_SEEDS:
            for p,g in finalists.items():
                pair=last[p] or (0,10)
                mode='sinusoid' if seed%2==0 else 'ou'
                # OU can exceed its nominal mean without a hard gust bound; kept as separate test.
                self.run(Job(p,g,seed,*pair,mode,1.),'extended_confirmation')
        self.state['status']='complete';self.state['active']=None;self.save()


def overnight_main():
    p=argparse.ArgumentParser(description='Step 74.3 frozen SAC/PI overnight campaign; resumable, no project source edits.')
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--scripts',type=Path,default=Path.home()/'Downloads/G1script')
    p.add_argument('--output',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof/Shielding eval/Overnight_74_3_v1')
    p.add_argument('--hours',type=float,default=14.,help='Budget per invocation; only launch a screen if estimated time remains')
    p.add_argument('--no-video',action='store_true',help='Disable video for all screens; cannot change when resuming')
    p.add_argument('--dry-run',action='store_true',help='Print plan without checking laptop assets or launching CUDA')
    a=p.parse_args();assert not sys.flags.optimize,'Do not run with python -O; assertions implement audit gates'
    if not math.isfinite(a.hours) or a.hours<=0:p.error('hours must be positive and finite')
    if a.dry_run:
        print(json.dumps(dict(selection=[asdict(j) for j in selection_jobs()],holdout_seeds=HOLDOUT_SEEDS,ladder_seeds=LADDER_SEEDS,extension_seeds=EXT_SEEDS,max_screens=MAX_SCREENS,hours=a.hours,selection_count=42,holdout_count=24,controls_max=12,ladder_or_fallback_count=36,extension_count=24),indent=2));return
    c=Campaign(a)
    try:c.execute()
    except BudgetStop as e:c.state.update(status='budget_stop',error=str(e));print(e,flush=True)
    except KeyboardInterrupt:c.state.update(status='interrupted',error='KeyboardInterrupt');print('Interrupted; completed screens retained.',flush=True)
    except Exception as e:
        c.state.update(status='error',error=repr(e));raise
    finally:
        c.save();c.bundle();c.lock.close()

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        sys.argv.pop(1); evaluator_main()
    else:raise SystemExit('Step 79 is worker-only; use --worker. Do not use the original overnight campaign audit for this changed correction limit.')

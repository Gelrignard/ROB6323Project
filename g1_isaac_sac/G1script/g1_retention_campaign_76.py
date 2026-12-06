#!/usr/bin/env python3
"""Step 76: matched 4096-step SAC retention pilot; incumbent mean-action anchor.
Verified v2 aerodynamic pipeline; original trainer and project files are not edited.
Experimental checkpoints are not approved for promotion.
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

# Nominal speed bands, total vector gust bound, max longitudinal scale.
# Stage transitions apply only at episode reset; no wind/scale jumps at a stage boundary.
PHASES=((28.,36.,.15,1.35),)*3  # identical difficulty; blocks only for accounting
def phase_index(k):return 0 if k<2048 else 1 if k<4096 else 2

def clip_gust(vector,limit):
    magnitude=vector.norm(dim=-1)
    return vector*(limit/magnitude.clamp_min(1e-12)).clamp(max=1.)[:,None]

def pulse_envelope(age,start):
    # 0.2 s raised-cosine rise, 1 s hold, 0.2 s decay, once per mean-wind segment.
    import torch
    x=torch.minimum((age-start)/.2,(start+1.4-age)/.2).clamp(0.,1.)
    return .5*(1.-torch.cos(math.pi*x))

def directional_scale(mean,episode_scale):
    import torch
    d=mean.square().sum(dim=-1)
    fraction=torch.where(d>1e-10,mean[:,0].square()/d.clamp_min(1e-10),0.)
    return 1.+(episode_scale-1.)*fraction.clamp(0.,1.)

def build_retention_update(original, anchor, weight):
    """Patch only the actor objective of the hash-verified SAC update in memory."""
    import inspect
    import textwrap
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('Invalid retention weight')
    source = textwrap.dedent(inspect.getsource(original))
    old = '    actor_loss = (alpha * logp - torch.minimum(aq1, aq2)).mean()'
    new = old + """
    base_actor_loss = actor_loss
    with torch.no_grad():
        reference_action = torch.tanh(_anchor.net(obs).chunk(2, dim=-1)[0])
    current_action = torch.tanh(self.actor.net(obs).chunk(2, dim=-1)[0])
    retention_mse = F.mse_loss(current_action, reference_action)
    actor_loss = base_actor_loss + _retention_weight * retention_mse"""
    metrics = "'actor_loss': actor_loss.item(),"
    assert source.count(old) == source.count(metrics) == 1
    source = source.replace(old, new).replace(metrics, metrics +
        " 'base_actor_loss': base_actor_loss.item(), 'retention_mse': retention_mse.item(),")
    namespace = dict(original.__globals__, _anchor=anchor, _retention_weight=weight)
    exec(compile(source, '<verified_sac_retention_update>', 'exec'), namespace)
    return namespace['update']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--scripts',type=Path,default=Path.home()/'Downloads/G1script')
    p.add_argument('--physical-archive',type=Path,default=Path.home()/'g1_physical_aero_audit.zip')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=88)
    p.add_argument('--crossing-weight',type=float,choices=(-0.5,),default=-0.5)
    p.add_argument('--minutes',type=float,default=300.,help='Safety cap; incomplete fixed budget is not accepted for selection')
    p.add_argument('--steps',type=int,default=4096,choices=(4096,))
    p.add_argument('--num-envs',type=int,choices=(64,),default=64)
    p.add_argument('--batch-limit',type=int,choices=(16,32,64),default=32)
    p.add_argument('--preflight',action='store_true',help='Verify source, mesh and asset hashes without initializing CUDA or training')
    a=p.parse_args();a.wake_hz=500;a.video=True
    if not math.isfinite(a.minutes) or a.minutes<=0: p.error("--minutes must be finite and positive")
    a.batch_limit=min(a.batch_limit,a.num_envs)
    a.scripts=a.scripts.resolve();a.output=a.output.resolve();a.physical_archive=a.physical_archive.resolve()
    pilot_hash=digest(Path(__file__))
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
    paths['candidate_checkpoint']=root/'runs/pure_sac/wind/20261201_110810_558926/sac_4254.pt'
    hashes = {k:digest(v) for k,v in paths.items()}
    expected = dict(EXPECTED, pipeline=PIPELINE_SHA, **{'wake_impl': '14bc0a4fb801aa5afae2d938216f50facc768b665cf3fbd01b62f4e9ce6da287', 'gpu_impl': 'af31b33d0224f64bbe3ee924f32f5726a9b12603ab149f7de1813e369441f477', 'ray_impl': '8cc0f768f819877ca2e75b9e00b2762b16e51b8098b8a72979ff09ce805e29d2', 'reduced_impl': '79505e5dcc33cee4842f2149a600f9944a45c2317624a52104125d8b910ae568', 'paired_impl': 'e29b299d769da5d2f200c2680e14aa3328803acda92cb416f0313b64fb49f762', 'wake_json': 'c2672b91ffa6bce6a7d50e45ae2c2389b5582b05800fdb8de3c77a8dfb2004ef', 'wake_npz': 'e5e4fb02170f86cacee9f1217c175d96073dbef3d3c854f1c40505146f4ae9ec', 'adaptive_json': 'd7adaf0b526858300a35cac34555ce8f2fb87ba590da38457f4e4c70b1d1d5ba', 'adaptive_npz': '684963d91afded51e05d98a4f6d24eafed54a0e5ccef986e09b477b42770e625', 'physical_archive': '99c9dba50927e7c5808f4175ee2a257f6369db5460235a41ac311b6e7753b361'})
    expected['candidate_checkpoint']='5c1e677c9cac856871e35f6ea3ffc5c0527d185818dc957884b1c0c0e01df47e'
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
        print(json.dumps(dict(preflight_pass=True,hashes=hashes,training_source_count=len(TRAINING_SHA),wrapper_sha256=pilot_hash),indent=2),flush=True)
        return
    import numpy as np
    import torch
    import warp as wp
    sys.path.insert(0, str(root))
    from g1_wind_sac_14.cfg import G1WindSACEnvCfg
    from g1_wind_sac_14.env import G1WindSACEnv
    from g1_wind_sac_14.robot_contract import validate_checkpoint_contract
    from g1_wind_sac_14.locomotion import FORMAT, fixed_forward_command, enable_straight_heading, enable_command_conditioning
    from g1_wind_sac_14.history import ObservationHistory
    from g1_wind_sac_14.sac import DirectActor
    from g1_wind_sac_14.audit import exclusive_outcomes
    h = load_module('_wake_training_helper', paths['helper'])
    e = load_module('_wake_training_pipeline', paths['pipeline'])
    _,_,local,_ = h.load(paths['archive'])
    z = dict(np.load(paths['fixture'],allow_pickle=False))
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(a.seed)
    saved = torch.load(paths['candidate_checkpoint'],map_location='cpu',weights_only=True)
    validate_checkpoint_contract(saved)
    if saved['format']!=FORMAT or tuple(saved['dimensions'])!=(336,14) or saved['sac_cfg']['history_len']!=4:
        raise RuntimeError('Checkpoint interface mismatch')
    stats=dict(robust_phase_env_steps=[0,0,0],robust_kind_env_steps=[0,0,0],peak_gust_fraction=0.,peak_applied_wind_mps=0.,max_scale=1.,peak_net_force_n=0.,pulse_env_steps=0,refreshes=0,pressure_only=0,holds=0,writes=0,reset_batches=0,reset_envs=0,
               reset_refreshes=0,falls=0,timeouts=0,crossing_steps=0,temporal=[],composer=[],
               gust_nonzero_control_steps=0,calm_env_steps=0,full_resolution_env_substeps=0,adaptive_env_substeps=0,wake_batch_calls=0)
    times=[]; sampled=set(range(5)) | set(range(250,a.steps,250))
    samples=[]; cpu_checks=[]; locomotion=[]; instances=[]
    gate=json.loads(paths['wake_json'].read_text()); ad=json.loads(paths['adaptive_json'].read_text())
    assert gate['development_pass'] and gate['samples_total']==139264 and gate['selected_budgets']==ad['selected_budgets']
    impl=load_module('live_wake_impl',paths['wake_impl']); gpu=load_module('live_gpu_impl',paths['gpu_impl']); gpu.wp=wp
    ray=load_module('live_ray_impl',paths['ray_impl']); red=load_module('live_reduced_impl',paths['reduced_impl']); pair=load_module('live_paired_impl',paths['paired_impl'])
    wp.init()
    class LivePipeline:
        def __init__(self,device):
            from scipy.spatial import ConvexHull
            self.device=str(device);self.names=list(z['body_names']); self.nb=30; self.beta=float(z['beta']);self.rec=float(z['recovery']);self.max_grid=[0,0]; self.depth_buffer=None; self.depth_capacity=0; self.depth_allocations=0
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
            if float(cfg.rewards.leg_crossing.weight)!=-0.5: raise RuntimeError("Unexpected base clearance reward weight")
            cfg.rewards.leg_crossing.weight=a.crossing_weight
            super().__init__(cfg)
            if float(self.cfg.rewards.leg_crossing.weight)!=a.crossing_weight: raise RuntimeError("Clearance reward configuration mismatch")
            if self._physics_handles_decimation or self.cfg.decimation!=10 or abs(float(self.physics_dt)-.002)>1e-7:
                raise RuntimeError('Unexpected physics schedule')
            if list(self._robot.body_names)!=list(z['body_names']): raise RuntimeError('Body order mismatch')
            keys=('wind_rho','wind_reference_height_m','wind_shear_exponent','wind_shear_min_height_m','wind_pressure_coefficient','wind_max_force_n')
            if [float(getattr(self.cfg,k)) for k in keys]!=[1.225,10.,.14,.25,1.,0.]:
                raise RuntimeError('Mesh helper uses fixed aerodynamic constants')
            self.pipe=LivePipeline(self.device)
            self.schedule=PilotSchedule(a.wake_hz);self.D=None;self.held=None;self.pending=False;self.k=0
            self.robust_rng=torch.Generator(device=self.device).manual_seed(a.seed+82731)
            n=self.num_envs; dev=self.device
            self.phase=torch.zeros(n,device=dev,dtype=torch.long);self.kind=self.phase.clone()
            self.lo=torch.zeros(n,device=dev);self.hi=self.lo.clone();self.cap=self.lo.clone()
            self.episode_scale=torch.ones(n,device=dev);self.pulse_sign=self.episode_scale.clone()
            self.ou=torch.zeros_like(self.wind_world)
            self.pulse_start=torch.zeros(n,device=dev)
            self._resample(torch.arange(n,device=dev),immediate=True)
            instances.append(self)
            if not cfg.wind_enable or cfg.wind_field!='stochastic_gust': raise RuntimeError('Training wind path is not enabled')
        def _resample(self,ids,immediate=False):
            # Parent initialization is unchanged. Subsequent resamples use a
            # separate seeded generator and per-episode difficulty parameters.
            if not hasattr(self,'robust_rng'):
                return super()._resample(ids,immediate)
            ids=ids.long().flatten()
            if not ids.numel(): return
            n=len(ids); dev=self.device
            rand=lambda:torch.rand(n,device=dev,generator=self.robust_rng)
            if immediate:
                phase=phase_index(self.k)
                lo,hi,cap,scale_max=PHASES[phase]
                self.phase[ids]=phase
                kind=rand(); self.kind[ids]=torch.where(kind<.10,0,torch.where(kind<.25,1,2))
                self.lo[ids]=torch.where(self.kind[ids]==1,10.,lo)
                self.hi[ids]=torch.where(self.kind[ids]==1,20.,hi)
                self.cap[ids]=torch.where(self.kind[ids]==0,0.,cap)
                self.episode_scale[ids]=torch.where((self.kind[ids]==2)&(rand()>=.30),1.+(scale_max-1.)*rand(),1.)
            speed=self.lo[ids]+(self.hi[ids]-self.lo[ids])*rand()
            speed=torch.where(self.kind[ids]==0,0.,speed)
            # 65% near longitudinal directions, balanced head/tail, remainder
            # continuous random headings. Coordinates are mission/world axes.
            longitudinal=(rand()<.65)
            long_heading=torch.where(rand()<.5,0.,math.pi)+(rand()-.5)*math.pi/6
            heading=torch.where(longitudinal,long_heading,rand()*2*math.pi)
            new=torch.stack((speed*torch.cos(heading),speed*torch.sin(heading),torch.zeros_like(speed)),-1)
            self._wind_speed[ids]=speed
            self._wind_from[ids]=new if immediate else self.wind_world[ids]
            self._wind_to[ids]=new; self._ramp_fraction[ids]=1. if immediate else 0.
            self._wind_age[ids]=0.; self._gust_world[ids]=0.; self.ou[ids]=0.
            self.pulse_sign[ids]=torch.where(rand()<.5,-1.,1.)
            self.pulse_start[ids]=.5+3.5*rand()
            if immediate:
                self.wind_world[ids]=new
                # Randomized bounded initial gust, including full longitudinal gust phases.
                noise=torch.randn((n,2),device=dev,generator=self.robust_rng)
                self.ou[ids,:2]=noise*(.5*self.cap[ids]*speed)[:,None]
                self.ou[ids]=clip_gust(self.ou[ids],speed*self.cap[ids])
                self._gust_world[ids]=self.ou[ids]
        def _advance_wind(self):
            if not hasattr(self,'robust_rng'):return super()._advance_wind()
            # Retain original mean resample/ramp and OU time constant; keep the
            # pulse out of OU state. Clip the *total* vector perturbation.
            dt=self.step_dt
            self._wind_age+=dt
            ids=(self._wind_age>=self.cfg.wind_resample_s).nonzero(as_tuple=True)[0]
            self._resample(ids,immediate=False)
            self._ramp_fraction.add_(dt/max(self.cfg.wind_ramp_s,1e-6)).clamp_(max=1.)
            f=self._ramp_fraction
            self.wind_world[:]=(1-f)*self._wind_from+f*self._wind_to
            mean=self.wind_world
            mag=mean.norm(dim=-1)
            decay=math.exp(-dt/.8)
            noise=torch.randn((self.num_envs,2),device=self.device,generator=self.robust_rng)
            self.ou[:,:2]=decay*self.ou[:,:2]+math.sqrt(1-decay*decay)*(self.cap*.5*mag)[:,None]*noise
            self.ou[:]=clip_gust(self.ou,mag*self.cap)
            pulse=pulse_envelope(self._wind_age,self.pulse_start)
            proposed=self.ou+mean*(self.pulse_sign*pulse*.5*self.cap)[:,None]
            self._gust_world[:]=clip_gust(proposed,mag*self.cap)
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
            # Apply the same intervention to force and COM moment, to the
            # adaptive and full-resolution references, and later CPU check.
            scale=directional_scale(self.wind_world,self.episode_scale)
            if check:
                raw_candidate=torch.cat((F,M),-1).detach().cpu().numpy().astype(np.float64)
                raw_reference=torch.cat((G,N),-1).detach().cpu().numpy().astype(np.float64)
                G=G*scale[:,None,None];N=N*scale[:,None,None]
            F=F*scale[:,None,None];M=M*scale[:,None,None]
            stats['refreshes']+=1
            if not bool(torch.isfinite(F).all() and torch.isfinite(M).all()):raise RuntimeError('Invalid wrench')
            if check:
                p,R,c,v,w,u,o=[x.detach().cpu().numpy().astype(np.float64) for x in state]
                candidate=torch.cat((F,M),-1).detach().cpu().numpy().astype(np.float64)
                reference=torch.cat((G,N),-1).detach().cpu().numpy().astype(np.float64)
                rel,ab=compare_loads(candidate,reference,p,c,o);power=np.sum(candidate[...,:3]*v+candidate[...,3:]*w,axis=(1,2));calm=np.linalg.norm(u,axis=1)==0
                if not np.isfinite(rel).all():raise RuntimeError('Nonfinite comparison')
                samples.append(dict(step=self.k,substep=j,P=p,R=R,C=c,V=v,W=w,U=u,O=o,candidate=candidate,reference=reference,relative=rel,absolute=ab,power=power,unscaled_candidate=raw_candidate,unscaled_reference=raw_reference,scale=scale.detach().cpu().numpy(),mean=self.wind_world.detach().cpu().numpy(),gust=self._gust_world.detach().cpu().numpy(),cap=self.cap.detach().cpu().numpy(),episode_scale=self.episode_scale.detach().cpu().numpy(),phase=self.phase.detach().cpu().numpy(),kind=self.kind.detach().cpu().numpy(),pulse_start=self.pulse_start.detach().cpu().numpy(),wind_age=self._wind_age.detach().cpu().numpy(),pulse_value=pulse_envelope(self._wind_age,self.pulse_start).detach().cpu().numpy()))
                stats['temporal'].append(dict(step=self.k,substep=j,max_relative=rel.max(0).tolist(),max_absolute=ab.max(0).tolist(),calm_count=int(calm.sum()),calm_pass_count=int(np.sum(power[calm]<=1e-9))))
                if np.any(rel>.05) or np.any(power[calm]>1e-9):
                    raise RuntimeError(f'Sampled aerodynamic numerical gate failed at step {self.k}, substep {j}')
                if j==0 and self.k in (0,500,1000):
                    cpu=self.pipe.cpu_reference(state)[None]*float(scale[0]);err,abs_err=compare_loads(reference[:1],cpu,p[:1],c[:1],o[:1]);ce,ca=compare_loads(candidate[:1],cpu,p[:1],c[:1],o[:1]);cpu_checks.append(dict(step=self.k,substep=j,env=0,cpu=cpu[0].tolist(),gpu_full_relative=err[0].tolist(),gpu_adaptive_relative=ce[0].tolist()))
                    if np.any(err>.01) or np.any(ce>.05) or not np.isfinite(cpu).all(): raise RuntimeError('CPU reference comparison failed')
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
            if not bool(torch.isfinite(action).all()): raise RuntimeError('Nonfinite training action')
            # Audit every applied control-step disturbance, before automatic resets.
            mean_mag=self.wind_world.norm(dim=-1);gust_mag=self._gust_world.norm(dim=-1)
            frac=torch.where(mean_mag>1e-6,gust_mag/mean_mag.clamp_min(1e-6),0.)
            if bool((gust_mag>self.cap*mean_mag+1e-5).any()):raise RuntimeError('Gust bound violated')
            for i,count in enumerate(torch.bincount(self.phase,minlength=3).tolist()):stats['robust_phase_env_steps'][i]+=count
            for i,count in enumerate(torch.bincount(self.kind,minlength=3).tolist()):stats['robust_kind_env_steps'][i]+=count
            stats['peak_gust_fraction']=max(stats['peak_gust_fraction'],float(frac.max()))
            stats['peak_applied_wind_mps']=max(stats['peak_applied_wind_mps'],float((self.wind_world+self._gust_world).norm(dim=-1).max()))
            stats['max_scale']=max(stats['max_scale'],float(directional_scale(self.wind_world,self.episode_scale).max()))
            stats['pulse_env_steps']+=int(((pulse_envelope(self._wind_age,self.pulse_start)>0)&(mean_mag>0)).sum())
            stats['gust_nonzero_control_steps']+=int(bool((self._gust_world.norm(dim=-1)>0).any()))
            stats['calm_env_steps']+=int((self._wind_speed==0).sum())
            self.schedule.begin();torch.cuda.synchronize(self.device);t=time.perf_counter()
            out=super().step(action);torch.cuda.synchronize(self.device);self.schedule.end()
            if self.k>=50 and self.k not in sampled:times.append((time.perf_counter()-t)*1000)
            nxt,rew,term,trunc,extra=out
            if not bool(torch.isfinite(nxt['policy']).all() and torch.isfinite(rew).all()): raise RuntimeError('Nonfinite training observation/reward')
            fall,timeout,done=exclusive_outcomes(term,trunc)
            if bool(done.any()) and not bool(torch.isfinite(extra['final_obs']['policy']).all()): raise RuntimeError('Nonfinite terminal observation')
            t=extra['wind_eval_telemetry']
            stats['peak_net_force_n']=max(stats['peak_net_force_n'],float(t['wind_net_force_world_n'].norm(dim=-1).max()))
            stats['falls']+=int(fall.sum());stats['timeouts']+=int(timeout.sum())
            stats['crossing_steps']+=int(((t['foot_separation_m']<0)|(t['knee_separation_m']<0)).sum())
            self.k+=1;return out
    # Reuse the hash-verified original SAC loop. The only replacement is the
    # environment class imported inside train.run(). No on-disk source changes.
    import csv
    import g1_wind_sac_14.env as env_module
    train=load_module('_verified_sac_trainer',root/'train_sac.py')
    args=['--stage','wind','--init_checkpoint',str(paths['candidate_checkpoint']),
          '--straight_heading','--path_tracking','--heading_gain','1.5',
          '--num_envs',str(a.num_envs),'--steps',str(a.steps),'--max_runtime_minutes',str(a.minutes),
          '--seed',str(a.seed),'--command_forward_mps','.5','--randomize_forward_command',
          '--command_min_mps','.25','--command_max_mps','.75','--command_center_probability','.25',
          '--history_len','4','--learning_starts','32768','--batch_size','1024',
          '--updates_per_step','1','--replay_capacity','262144','--replay_strategy','uniform',
          '--actor_lr','5e-6','--preserve_alpha','--critic_warmup_updates','512',
          '--forward_error_weight','4','--height_weight','.5','--target_height','.72',
          '--flat_orientation_weight','-1','--gate_start_mps','36','--wind_max','36',
          '--wind_min_fraction','0','--wind_calm_probability','.1',
          '--wind_pressure_coefficient','1','--wind_reference_height_m','10',
          '--wind_shear_exponent','.14','--wind_force_cap_n','0',
          '--save_every','2048','--log_every','128','--video','--video_length','200','--video_interval','1000']
    original_argv=sys.argv[:]
    try:
        sys.argv=[str(root/'train_sac.py')]+args
        ta=train.get_args()
    finally: sys.argv=original_argv
    ta.aerodynamic_backend='adaptive_mesh_wake_500hz_v2'
    ta.robust_gust_training=dict(phases=PHASES, calm_fraction=.10, low_wind_fraction=.15, longitudinal_heading_fraction=.65, nominal_scale_fraction=.30, pulse_rise_s=.2, pulse_hold_s=1., pulse_fall_s=.2, pulse_start_s=[.5,4.],initial_gust_randomized=True, scale_formula='1+(episode_scale-1)*mean_x^2/mean_norm^2', bounded_vector_gust=True, train_pi=False, fixed_steps=a.steps)
    ta.gait_refinement_crossing_weight=a.crossing_weight
    ta.retention_weight=1.0
    ta.retention_objective='MSE of deterministic normalized actions on all current replay observations; frozen initial SAC4254 actor'
    ta.retention_reference_sha256=hashes['candidate_checkpoint']
    ta.integration_audit_output=str(a.output)
    ta.integration_wrapper_sha256=pilot_hash
    ta.experimental_smoke_test=False
    ta.experimental_adaptation_run=True
    ta.aerodynamic_input_hashes=hashes
    original_class=env_module.G1WindSACEnv
    env_module.G1WindSACEnv=Pilot
    # Retain original critic, alpha, optimizer schedule and replay. Modify only actor objective in memory.
    from g1_wind_sac_14.sac import SACAgent
    original_update=SACAgent.update
    import copy
    anchor=None; retention_update=None
    update_audit=dict(count=0,actor_enabled=0,last_metrics=None,retention_weight=ta.retention_weight,retention_trace=[],retention_sum=0.,retention_max=0.,anchor_initial_match=False,anchor_final_match=False)
    def audited_update(agent,batch):
        nonlocal anchor, retention_update
        if anchor is None:
            if agent.num_updates!=0: raise RuntimeError('Unexpected initial update count')
            anchor=copy.deepcopy(agent.actor).requires_grad_(False).eval()
            update_audit['anchor_initial_match']=all(torch.equal(t.detach().cpu(),saved['agent']['actor'][k]) for k,t in anchor.state_dict().items())
            if not update_audit['anchor_initial_match']: raise RuntimeError('Anchor does not match incumbent checkpoint')
            retention_update=build_retention_update(original_update,anchor,ta.retention_weight)
        metrics=retention_update(agent,batch)
        if not math.isclose(metrics['actor_loss'],metrics['base_actor_loss']+ta.retention_weight*metrics['retention_mse'],rel_tol=1e-6,abs_tol=1e-7):
            raise RuntimeError('Retention objective reconstruction failed')
        if metrics['actor_update_enabled']:
            update_audit['retention_sum']+=metrics['retention_mse']
            update_audit['retention_max']=max(update_audit['retention_max'],metrics['retention_mse'])
        if agent.num_updates==1 or agent.num_updates%128==0 or agent.num_updates==513:
            update_audit['retention_trace'].append(dict(update=agent.num_updates,**metrics))
        if not all(math.isfinite(float(v)) for v in metrics.values()):
            raise RuntimeError('Nonfinite SAC update metrics')
        update_audit['count']+=1
        update_audit['actor_enabled']+=int(metrics['actor_update_enabled'])
        update_audit['last_metrics']=dict(metrics)
        return metrics
    SACAgent.update=audited_update
    started=time.monotonic();error=None
    try:
        train.run(ta)
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        env_module.G1WindSACEnv=original_class
        SACAgent.update=original_update
        # Preserve diagnostics even on a failed smoke test; do not label a
        # partial run as successful or promote any experimental checkpoint.
        result=dict(note='Step 76 4096-step retention-regularized SAC; warm-start SAC4254; same seed88 distribution and original reward; no physical validation or promotion approval',settings=vars(a),training_args=vars(ta),hashes=hashes,wrapper_sha256=pilot_hash,counts=stats,elapsed_s=time.monotonic()-started,error=error,training_approved=False)
        runs=[]
        for path in (root/'runs/pure_sac/wind').glob('*/run_config.json'):
            try:
                if json.loads(path.read_text()).get('integration_audit_output')==str(a.output): runs.append(path.parent)
            except (OSError,ValueError): pass
        result['run_dirs']=[str(path) for path in runs]
        if samples:
            arrays={k:np.asarray([r[k] for r in samples]) for k in samples[0]}
            rel=arrays['relative'];calm=np.linalg.norm(arrays['U'],axis=-1)==0;pw=arrays['power']
            result.update(reference_count=int(rel.shape[0]*rel.shape[1]),reference_pass_count=int(np.sum(rel.max(-1)<=.05)),max_reference_relative=rel.max((0,1)).tolist(),max_reference_absolute=arrays['absolute'].max((0,1)).tolist(),calm_sample_count=int(calm.sum()),calm_sample_pass_count=int(np.sum(pw[calm]<=1e-9)),cpu_checks=cpu_checks)
            with a.output.with_suffix('.npz').open('xb') as f:np.savez_compressed(f,**arrays)
            result['npz_sha256']=digest(a.output.with_suffix('.npz'))
        env=instances[0] if len(instances)==1 else None
        result['completed_steps']=env.k if env is not None else 0
        result['mean_control_ms']=statistics.mean(times) if times else None
        result['source_unchanged']=digest(Path(__file__))==pilot_hash and all(digest(v)==hashes[k] for k,v in paths.items()) and all(digest(root/n)==sh for n,sh in TRAINING_SHA.items())
        completed=result['completed_steps']
        expected_updates=max(0,completed-math.ceil(max(ta.learning_starts,ta.batch_size)/a.num_envs)+1)*ta.updates_per_step
        sampled_completed={k for k in sampled if k<completed}
        if anchor is not None:
            update_audit['anchor_final_match']=all(torch.equal(t.detach().cpu(),saved['agent']['actor'][k]) for k,t in anchor.state_dict().items())
        update_audit['mean_active_retention_mse']=update_audit['retention_sum']/max(1,update_audit['actor_enabled'])
        result['update_audit']=update_audit
        result['retention_audit_pass']=bool(update_audit['anchor_initial_match'] and update_audit['anchor_final_match'] and update_audit['actor_enabled']>0 and update_audit['retention_max']>0 and math.isfinite(update_audit['retention_sum']))
        result['expected_actor_updates']=max(0,expected_updates-ta.critic_warmup_updates)
        result['sampled_peak_reference_wind_mps']=float(np.linalg.norm(arrays['U'],axis=-1).max()) if samples else None
        result['expected_sac_updates']=expected_updates
        result['final_metrics']=None;result['optimizer_audit_pass']=False
        if len(runs)==1 and (runs[0]/'train_metrics.csv').is_file():
            with (runs[0]/'train_metrics.csv').open() as f: rows=list(csv.DictReader(f))
            if rows:
                result['final_metrics']=rows[-1]
                try:
                    updates=int(rows[-1]['sac_updates'])
                    finite=all(math.isfinite(float(row[key])) for row in rows if row['sac_updates']!='0' for key in ('critic_loss','actor_loss','alpha') if row[key]!='')
                    logged_step=int(rows[-1]['step'])
                    result['csv_final_step_lag']=completed-logged_step
                    result['metrics_csv_sha256']=digest(runs[0]/'train_metrics.csv')
                    ckpt=runs[0]/f'sac_{completed}.pt'
                    if ckpt.is_file():
                        end_ckpt=torch.load(ckpt,map_location='cpu',weights_only=True)
                        actor_changed=any(not torch.equal(t,saved['agent']['actor'][k]) for k,t in end_ckpt['agent']['actor'].items())
                        critic_changed=any(not torch.equal(t,saved['agent']['critic'][k]) for k,t in end_ckpt['agent']['critic'].items())
                        result.update(final_checkpoint=str(ckpt),final_checkpoint_sha256=digest(ckpt),actor_changed=actor_changed,critic_changed=critic_changed)
                        logged_expected=max(0,logged_step-math.ceil(max(ta.learning_starts,ta.batch_size)/a.num_envs)+1)*ta.updates_per_step
                        result['optimizer_audit_pass']=bool(0<=completed-logged_step<ta.log_every and updates==logged_expected and end_ckpt['step']==completed and end_ckpt['agent']['num_updates']==expected_updates==update_audit['count'] and update_audit['actor_enabled']==result['expected_actor_updates'] and expected_updates>ta.critic_warmup_updates and finite and actor_changed and critic_changed and all(bool(torch.isfinite(t).all()) for name in ('actor','critic','critic_target') for t in end_ckpt['agent'][name].values()) and bool(torch.isfinite(end_ckpt['agent']['log_alpha']).all()))
                except (ValueError,KeyError,TypeError,RuntimeError) as exc: result['optimizer_audit_error']=str(exc)
        structural=bool(env is not None and completed>0 and completed==a.steps and stats['refreshes']==stats['writes']==10*completed and stats['pressure_only']==stats['holds']==0 and stats['reset_batches']==stats['reset_refreshes']+int(env.pending) and stats['full_resolution_env_substeps']+stats['adaptive_env_substeps']==10*a.num_envs*completed and len(stats['temporal'])==len(stats['composer'])==10*len(sampled_completed) and stats['gust_nonzero_control_steps']>0)
        result['structural_pass']=structural
        result['numerical_pass']=bool(samples and result['reference_count']==result['reference_pass_count'] and result['calm_sample_count']==result['calm_sample_pass_count'] and len(cpu_checks)==sum(k<completed for k in (0,500,1000)) and all(max(x['gpu_full_relative'])<=.01 and max(x['gpu_adaptive_relative'])<=.05 for x in cpu_checks))
        result['disturbance_audit_pass']=bool(sum(stats['robust_phase_env_steps'])==sum(stats['robust_kind_env_steps'])==completed*a.num_envs and stats['robust_phase_env_steps'][0]>0 and stats['robust_phase_env_steps'][1]>0 and stats['robust_phase_env_steps'][2]==0 and all(x>0 for x in stats['robust_kind_env_steps']) and stats['pulse_env_steps']>0 and stats['peak_gust_fraction']<=.15001 and stats['peak_applied_wind_mps']<=41.4001 and stats['max_scale']<=1.350001)
        result['adaptation_run_pass']=bool(result['retention_audit_pass'] and result['disturbance_audit_pass'] and error is None and structural and result['numerical_pass'] and result['source_unchanged'] and result['optimizer_audit_pass'])
        with a.output.open('x') as f:json.dump(result,f,indent=2,default=str,allow_nan=False)
        print('[INTEGRATION AUDIT]',a.output,'adaptation_run_pass=',result['adaptation_run_pass'],flush=True)
        if error is None and not result['adaptation_run_pass']: raise RuntimeError('Adaptation audit failed; do not promote checkpoints')

# Populated from the verified archive, not guessed at runtime.
PIPELINE_SHA = 'd5afe48187c7d77ff6d70bc34822f76484a0cd212514718ab2c1b1140d8139e7'
TRAINING_SHA = {'evaluate_sac.py': 'c40e039e6eb4a28cd8ae52775d3cc10ac969c118bb7c053eafb9176864b73342', 'g1_wind_sac_14/__init__.py': '534a4935d670ba5bd9a2a159a575c8977d9e846ca4faba3d8ab93b542c6d60cf', 'g1_wind_sac_14/aerodynamics.py': '42eeb891031a1a4b06e91fa287dd9d8265d784be4bc5f056ff824c1d494a57b0', 'g1_wind_sac_14/audit.py': '2e1cfef3fac4bb6ac1c218d767539e6abf6d6276549dfbe160e66684ae287fb6', 'g1_wind_sac_14/cfg.py': 'b754ad1dc650aaa59628904ad918035db0b6a0c56984dd51c9079c6088038b60', 'g1_wind_sac_14/env.py': '26849446f92c47dcb70546dea69576cde0adcd0b1ec718c70b2dfdfcf122b41b', 'g1_wind_sac_14/history.py': '2f193218182ba50e00f577c938b54e1c78e24fe54fa7f18b2aa7463c9e42ed9f', 'g1_wind_sac_14/leg_collision.py': 'b7d031a5b53f519a4cad2eb350e1865d4b4962e2018e25a2e22981b96c98f20d', 'g1_wind_sac_14/locomotion.py': '5af47f941f81d6083929440f96bb313461f23daff787eda5a365a22e37c7e9dc', 'g1_wind_sac_14/recording.py': 'da040ce6239d976116526dca210fed0f1f24c04d63b81ffd1c333d98deda48f3', 'g1_wind_sac_14/robot_contract.py': '972ecac8384face5136a2e7eef2bfd1e2c6746b1d7f84f5771ea2a1a7ad403db', 'g1_wind_sac_14/sac.py': '108640b6d66f8efd8c911785e1c347f56bfa2e17cbe5f97f00513e412fe7eb79', 'g1_wind_sac_14/schedules.py': '265d8f8e96ecf2b60dfe9946d7f12f680336c1cf1b89e5b6821d88d4c79c375f', 'g1_wind_sac_14/storms.py': 'ffa309a4d590d5afd4d84e6a00f6ac10a1266c826ffd67048d422b8104b94f55', 'g1_wind_sac_14/usd_leg_collision.py': 'dffaff284b32106db4e8018793f52453822469bdaae528a43eab68cd93c18b15', 'g1_wind_sac_14/wind_math.py': '8dfd4c540b79bd61fc709c868b10830d4cc320f4e0dde41fea30962836ba3af3', 'train_sac.py': 'c1978daf5e31b2dbddd4ffc24c28182ec744032ef47b63f63fa8239fa606671c'}



def campaign_main():
    """Run one matched 4096-step pilot, then gate frozen-policy evaluations."""
    import os, subprocess, signal, fcntl, shutil
    p=argparse.ArgumentParser(description='Step 76: retention pilot and conditional evaluation')
    p.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof')
    p.add_argument('--scripts',type=Path,default=Path.home()/'Downloads/G1script')
    p.add_argument('--output',type=Path,default=None)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if sys.flags.optimize: p.error('Audit assertions must be enabled')
    root=a.root.resolve(); scripts=a.scripts.resolve(); source=Path(__file__).resolve()
    worker=scripts/'g1_overnight_74_3.py'; worker_sha='cdd59f26aeb31a174ff23ab586d764071eeb3f5d459923b1477b5fb5eae70fbb'
    if digest(worker)!=worker_sha: raise RuntimeError('Evaluator hash mismatch')
    m=load_module('_step76_worker',worker)
    if a.dry_run:
        print('4096 steps, seed 88, retention 1.0, incumbent warm-start; then 30/36 seed90 full PI 1.35x; if eligible, 0/10 seed320 half PI; if full gate and RMSE <=0.1278, fresh 30/36 seed95 OU full PI. No promotion.');return
    out=(a.output or root/'Shielding eval'/'Retention_76_v1').resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    report=dict(status='running',source_sha256=digest(source),worker_sha256=worker_sha,records=[],promotion='None; manual review required')
    paths=[]; training_path=out/'training.json'; train_run=None
    def save():m.atomic_json(out/'summary.json',report)
    def launch(cmd,log):
        if shutil.disk_usage(out).free<3*2**30:raise RuntimeError('Less than 3 GiB free disk space')
        print('RUN:',log,flush=True)
        with log.open('x') as f:
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:rc=proc.wait()
            except KeyboardInterrupt:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                raise
        if rc:raise RuntimeError(f'Exit {rc}; inspect {log}')
    def next_log(folder):
        i=1
        while (folder/f'run_{i:03d}.log').exists():i+=1
        return folder/f'run_{i:03d}.log'
    try:
        save()
        if not training_path.exists():
            if training_path.with_suffix('.npz').exists():raise RuntimeError('Incomplete training output exists; use a new --output directory')
            launch([sys.executable,str(source),'--train-worker','--root',str(root),'--scripts',str(scripts),'--output',str(training_path),'--seed','88','--steps','4096','--minutes','60'],next_log(out))
        d=json.loads(training_path.read_text());train_run=Path(d['run_dirs'][0]) if len(d['run_dirs'])==1 else None
        assert d['adaptation_run_pass'] and d['source_unchanged'] and d['wrapper_sha256']==digest(source)
        assert d['completed_steps']==4096 and d['settings']['seed']==88 and d['settings']['num_envs']==64 and d['training_args']['retention_weight']==1.
        assert d['expected_sac_updates']==3585 and d['expected_actor_updates']==3073
        assert d['reference_count']==d['reference_pass_count']==13440
        assert d['npz_sha256']==digest(training_path.with_suffix('.npz'))
        assert train_run is not None and d['metrics_csv_sha256']==digest(train_run/'train_metrics.csv')
        ckpt=Path(d['final_checkpoint']);sha=d['final_checkpoint_sha256'];assert ckpt==train_run/'sac_4096.pt' and digest(ckpt)==sha
        # Independently reconstruct the sampled training wrench errors and power.
        import numpy as np
        with np.load(training_path.with_suffix('.npz'),allow_pickle=False) as n:
            F,M=n['candidate'][...,:3],n['candidate'][...,3:];f,mm=n['reference'][...,:3],n['reference'][...,3:]
            ground=n['P'][:,:,0].copy();ground[...,2]=n['O'][...,2];arm=n['C']-ground[:,:,None]
            df,dm=F-f,M-mm;dg=dm+np.cross(arm,df);mg=mm+np.cross(arm,f)
            norm=lambda x:np.linalg.norm(x.reshape(x.shape[0],x.shape[1],-1),axis=-1)
            ab=np.stack((norm(df.sum(2)),norm(dg.sum(2)),norm(df),norm(dm)),axis=-1)
            den=np.stack((norm(f.sum(2)),norm(mg.sum(2)),norm(f),norm(mm)),axis=-1)
            rel=ab/np.maximum(den,1e-12);assert rel.shape==(210,64,4) and np.isfinite(rel).all() and rel.max()<=.05
            assert np.allclose(rel,n['relative'],rtol=1e-12,atol=1e-12) and np.allclose(ab,n['absolute'],rtol=1e-12,atol=1e-12)
            power=(F*n['V']+M*n['W']).sum((2,3));assert np.allclose(power,n['power'],rtol=1e-12,atol=1e-12)
            calm=np.linalg.norm(n['U'],axis=-1)==0;assert int(calm.sum())==d['calm_sample_count'] and np.all(power[calm]<=1e-9)
            for k,raw in [('candidate','unscaled_candidate'),('reference','unscaled_reference')]:
                assert np.array_equal(n[k],(n[raw].astype(np.float32)*n['scale'][...,None,None]).astype(np.float64))
        report['training']=dict(checkpoint=str(ckpt),sha256=sha,steps=4096,raw_audit_pass=True,elapsed_s=d['elapsed_s'],json_sha256=digest(training_path));save()
        m.POLICIES['ret4096']=(str(ckpt.relative_to(root)),sha)
        jobs=[m.Job('ret4096','full',90,30,36,'sinusoid',1.35),m.Job('ret4096','half',320,0,10,'sinusoid',1.),m.Job('ret4096','full',95,30,36,'ou',1.35)]
        for i,j in enumerate(jobs):
            folder=out/j.key;folder.mkdir(exist_ok=True);path=folder/'result.json';video=i==0
            if not path.exists():
                if path.with_suffix('.npz').exists():raise RuntimeError('Incomplete screen; use new --output directory')
                kp,ki=m.GAINS[j.gain]
                cmd=[sys.executable,str(worker),'--worker','--root',str(root),'--scripts',str(scripts),'--checkpoint',str(ckpt),'--checkpoint-sha256',sha,'--seed',str(j.seed),'--wind-speeds',str(j.low),str(j.high),'--wind-mode',j.mode,'--longitudinal-scale',str(j.scale),'--controller','cascade','--pi-kp',str(kp),'--pi-ki',str(ki),'--output',str(path)]
                if video:cmd+=['--video']
                launch(cmd,next_log(folder))
            r=m.audit_screen(path,j,worker_sha,video);paths.append((j.key,path));report['records'].append(r);save()
            print(j.key, 'strict',r['strict'],'falls',r['falls'],'crossings',r['crossing'],flush=True)
            passed=m.eligible(r) if i!=1 else (r['full_gate'] and m.safety(r) and r['rmse']<=.1278)
            if not passed:report.update(status='gate_failed',reason=j.key);break
        else:report['status']='candidate_for_review'
    except KeyboardInterrupt:report['status']='interrupted'
    except Exception as e:report.update(status='error',error=repr(e));raise
    finally:
        save();archive=out/'G1_retention_76_review.zip';tmp=archive.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            z.write(source,'source/'+source.name);z.write(worker,'source/'+worker.name);z.write(out/'summary.json','summary.json')
            if training_path.exists():z.write(training_path,'training/training.json')
            if train_run is not None:
                for name in ('run_config.json','train_metrics.csv'):
                    f=train_run/name
                    if f.is_file():z.write(f,'training/'+name)
            for key,path in paths:
                for f in (path,path.with_name(path.stem+'_rollouts.csv'),path.with_name(path.stem+'_conditions.csv'),path.parent/'runtime_configuration.json'):
                    if f.is_file():z.write(f,key+'/'+f.name)
            for f in out.rglob('run_*.log'):z.write(f,'logs/'+str(f.relative_to(out)))
        os.replace(tmp,archive);lock.close();print('Review archive:',archive,'Status:',report['status'],flush=True)

if __name__=='__main__':
    if '--train-worker' in sys.argv:
        sys.argv.remove('--train-worker');main()
    else:campaign_main()

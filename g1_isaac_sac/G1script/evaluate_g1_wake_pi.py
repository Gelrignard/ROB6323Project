#!/usr/bin/env python3
"""Step 84: frozen SAC wake-model schedule validation. No forced resets.
Requires the verified audit_g1_dynamic_wake_v2.py in the same directory.
Uses the frozen SAC evaluator with candidate-only forces after initialization; refresh at substeps 0 and 5; pressure
at substeps 2, 4, 7, 9, full wrench held otherwise. Samples fresh candidate at selected
steps to quantify temporal error on live states. No project source edits.
"""
import argparse, csv, hashlib, importlib.util, inspect, json, math, sys, time, zipfile
from pathlib import Path

EXPECTED = {
 'helper':'92d1e3a9bd46fb98782249cd58d82c5b5a6aea5f1c66640487e1ce139376cf3b',
 'archive':'acb7f94bc776e93a7a28758593b56e61f9d955457726b906d906e88dcfb51c24',
 'fixture':'44db8c2981bf2780e058a96df69644d512c6b3f2b63a1bd2c1d53c015802a8cf',
 'checkpoint':'2485d701dafbcc6a1963ce0ffbfd505e0f890d0539095d73ae8502020d6a359c',
 'env':'26849446f92c47dcb70546dea69576cde0adcd0b1ec718c70b2dfdfcf122b41b',
 'evaluator':'c40e039e6eb4a28cd8ae52775d3cc10ac969c118bb7c053eafb9176864b73342',
}
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tensor(x):return x.torch if hasattr(x,'torch') else x

def quat_matrix(q):
    import torch
    q=q/torch.linalg.vector_norm(q,dim=-1,keepdim=True).clamp_min(1e-12)
    x,y,z,w=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),dim=-1).reshape(*q.shape[:-1],3,3)

class Schedule:
    def __init__(self):self.invalidate();self.begin()
    def invalidate(self):self.valid=False;self.wrench=False
    def begin(self):self.j=0
    def action(self):
        if not 0<=self.j<10:raise RuntimeError('Unexpected substep')
        if self.j in (0,5) or not self.valid:
            self.valid=True;self.wrench=True;result='refresh'
        elif self.j in (2,4,7,9) or not self.wrench:
            self.wrench=True;result='pressure'
        else:result='hold'
        self.j+=1;return result
    def end(self):
        if self.j!=10:raise RuntimeError(f'Expected 10 wind calls, got {self.j}')

def errors(F,M,G,N,c,p,o):
    import torch
    origin=p[:,0].clone();origin[:,2]=o[:,2]
    arm=c-origin[:,None];FM=M+torch.cross(arm,F,dim=-1);GM=N+torch.cross(arm,G,dim=-1)
    norm=lambda a:torch.linalg.vector_norm(a,dim=-1)
    df=norm((G-F).sum(1));dm=norm((GM-FM).sum(1));bf=norm(G-F).sum(1);bm=norm(GM-FM).sum(1)
    return dict(force_abs_n=df,moment_abs_nm=dm,net_force_error=df/norm(F.sum(1)).clamp_min(1e-8),
      net_moment_error=dm/norm(FM.sum(1)).clamp_min(1e-8),body_force_error=bf/norm(F).sum(1).clamp_min(1e-8),
      body_ground_moment_error=bm/norm(FM).sum(1).clamp_min(1e-8))

def make_raster_kernel():
    global wp
    import warp as wp
    @wp.kernel
    def raster_gpu(tris:wp.array(dtype=wp.vec3), owners:wp.array(dtype=wp.int32), A:wp.array(dtype=wp.mat33), T:wp.array(dtype=wp.vec3), lower:wp.array(dtype=wp.vec2), sizes:wp.array(dtype=wp.vec2i), depth:wp.array(dtype=wp.float32), ny:int,nz:int,h:float):
        e,k=wp.tid();b=owners[k];bi=e*30+b
        p0=A[bi]*tris[k*3]+T[bi];p1=A[bi]*tris[k*3+1]+T[bi];p2=A[bi]*tris[k*3+2]+T[bi];lo=lower[e];sz=sizes[e]
        aa=p1[1]-p0[1];bb=p2[1]-p0[1];cc=p1[2]-p0[2];dd=p2[2]-p0[2];det=aa*dd-bb*cc
        if wp.abs(det)>1.0e-16:
            iy0=wp.max(0,int(wp.ceil((wp.min(p0[1],wp.min(p1[1],p2[1]))-lo[0])/h-0.5)));iy1=wp.min(sz[0]-1,int(wp.floor((wp.max(p0[1],wp.max(p1[1],p2[1]))-lo[0])/h-0.5)))
            iz0=wp.max(0,int(wp.ceil((wp.min(p0[2],wp.min(p1[2],p2[2]))-lo[1])/h-0.5)));iz1=wp.min(sz[1]-1,int(wp.floor((wp.max(p0[2],wp.max(p1[2],p2[2]))-lo[1])/h-0.5)))
            for i in range(iy0,iy1+1):
                y=lo[0]+(float(i)+0.5)*h-p0[1]
                for j in range(iz0,iz1+1):
                    zz=lo[1]+(float(j)+0.5)*h-p0[2];u=(dd*y-bb*zz)/det;v=(aa*zz-cc*y)/det
                    if u>=-1.0e-6 and v>=-1.0e-6 and u+v<=1.000001:
                        x=p0[0]+u*(p1[0]-p0[0])+v*(p2[0]-p0[0]);wp.atomic_max(depth,(bi*ny+i)*nz+j,x)
    return raster_gpu

class Pipeline:
    def __init__(self,helper,local,z,device,grid,mode):
        import numpy as np
        import torch
        from scipy.spatial import ConvexHull
        self.h=helper; self.device=torch.device(device);self.grid=grid
        self.names=list(z['body_names']);self.pixel=float(z['pixel_m']);self.beta=float(z['beta']);self.recovery=float(z['recovery'])
        self.kernel=make_raster_kernel();wp.init();hv=[];hb=[]
        for i,n in enumerate(self.names):
            v=np.unique(local[n].reshape(-1,3),axis=0);v=v[ConvexHull(v).vertices];hv.append(v);hb.extend([i]*len(v))
        self.groups=helper.grouped_hulls(np.concatenate(hv),np.asarray(hb),self.device)
        tri=np.concatenate([local[n] for n in self.names]);owners=np.repeat(np.arange(30),[len(local[n]) for n in self.names])
        if len(tri)!=394788:raise RuntimeError('Unexpected triangle count')
        def t(x,dtype=torch.float32):return torch.as_tensor(x,device=self.device,dtype=dtype).contiguous()
        self.tr=t(tri.reshape(-1,3));self.owners=t(owners,torch.int32);self.trw=wp.from_torch(self.tr,dtype=wp.vec3);self.ow=wp.from_torch(self.owners,dtype=wp.int32)
        panel=z['panel_very_coarse'];self.idx=t(panel[:,0],torch.long);self.lp=t(panel[:,1:4]);self.normal=t(panel[:,4:7]);self.area=t(panel[:,7]);self.width=t(z['width']);self.blocks=[torch.arange(i,i+3,device=self.device) for i in range(0,30,3)];self.offsets=t([[0,0],[0,1],[1,0],[1,1]],torch.long)
        self.fn=torch.compile(helper.wake_chunk,fullgraph=True,dynamic=False) if mode=='compiled' else helper.wake_chunk
        self.max_grid=[0,0]
    def refresh(self,state):
        import torch
        st=self.h.gpu_frames(state,self.groups,self.pixel);p,R,_,_,_,_,_,B,lo,sizes,_=st;E=len(p);ny=nz=self.grid
        actual=sizes.amax(0).tolist();self.max_grid=[max(a,int(b)) for a,b in zip(self.max_grid,actual)]
        if min(actual)<=0 or max(actual)>self.grid:raise RuntimeError(f'Raster capacity exceeded: {actual} > {self.grid}; no clipping permitted')
        A=(B.transpose(1,2)[:,None]@R).reshape(-1,3,3).contiguous();T=(p@B).reshape(-1,3).contiguous();lo=lo.contiguous();sizes=sizes.contiguous()
        depth=torch.full((E,30,ny,nz),-torch.inf,device=self.device);torch.cuda.synchronize(self.device)
        wp.launch(self.kernel,dim=(E,len(self.tr)//3),inputs=[self.trw,self.ow,wp.from_torch(A,dtype=wp.mat33),wp.from_torch(T,dtype=wp.vec3),wp.from_torch(lo,dtype=wp.vec2),wp.from_torch(sizes,dtype=wp.vec2i),wp.from_torch(depth.reshape(-1),dtype=wp.float32),ny,nz,self.pixel],device=str(self.device));wp.synchronize_device(str(self.device))
        D=self.h.wake_lookup(st,depth,self.idx,self.lp,self.width,self.beta,self.recovery,self.pixel,self.fn,self.blocks,self.offsets)
        return D
    def pressure(self,state,D):return self.h.pressure(*state,D,self.idx,self.lp,self.normal,self.area)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','checkpoint','archive','fixture','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--num-envs',type=int,default=16);p.add_argument('--steps',type=int,default=200);p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--headings',type=float,nargs='+',default=[270]);p.add_argument('--wind-speed',type=float,default=18.);p.add_argument('--seed',type=int,default=59)
    p.add_argument('--pi-limit',type=float,default=0.20);p.add_argument('--sample-steps',type=int,default=11);p.add_argument('--gust-fractions',type=float,nargs='+',default=[0.15]);p.add_argument('--video',action='store_true');p.add_argument('--grid',type=int,default=320);p.add_argument('--mode',choices=['compiled','eager'],default='compiled');a=p.parse_args();a.reset_steps=[]
    if not math.isfinite(a.pi_limit) or not 0<=a.pi_limit<=0.25:p.error('pi-limit must be within [0, 0.25] m/s')
    if not 0<=a.warmup<a.steps<=1000 or not 1<=a.num_envs<=32 or not 280<=a.grid<=512 or a.wind_speed<=0:p.error('Invalid pilot settings (1..32 envs)')
    if a.steps!=1000 or not all(math.isfinite(g) and 0<=g<1 for g in a.gust_fractions) or len(set(a.gust_fractions))!=len(a.gust_fractions) or len(set(a.headings))!=len(a.headings):p.error('Use full 1000 steps, unique headings and gust fractions in [0,1)')
    if not 3<=a.sample_steps<=a.steps-a.warmup:p.error('sample-steps must be between 3 and measured control steps')
    if a.output.exists():raise FileExistsError(a.output)
    root=a.root.resolve();ev=root/'evaluate_sac.py';src=root/'g1_wind_sac_14/env.py';ck=a.checkpoint.resolve();helperpath=Path(__file__).with_name('audit_g1_dynamic_wake_v2.py')
    paths=dict(helper=helperpath,archive=a.archive,fixture=a.fixture,checkpoint=ck,env=src,evaluator=ev)
    hashes={k:digest(v) for k,v in paths.items()}
    if hashes!=EXPECTED:raise RuntimeError('Input changed: '+str({k:(EXPECTED[k],v) for k,v in hashes.items() if v!=EXPECTED[k]}))
    with zipfile.ZipFile(a.archive) as f:
        for name in f.namelist():
            if name in ('robot_assets/g1.xml','robot_assets/manifest.json') or name.startswith('robot_assets/meshes/'):
                if not name.endswith('/') and hashlib.sha256(f.read(name)).hexdigest()!=digest(root/name):raise RuntimeError('Active asset differs: '+name)
    import numpy as np
    import torch
    spec=importlib.util.spec_from_file_location('_g1_aero_v2',helperpath);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
    _,_,local,_=h.load(a.archive);z=dict(np.load(a.fixture,allow_pickle=False));torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    sys.path.insert(0,str(root));import g1_wind_sac_14.env as envmod
    Original=envmod.G1WindSACEnv;cases=[];results=[];model="mesh_wake";gust=0.;samples=set(np.linspace(a.warmup,a.steps-1,a.sample_steps,dtype=int).tolist());pipe=None; composer_contract={}
    samples.update(k+1 for k in a.reset_steps)
    samples.update(range(min(50,a.steps)))  # dense early transient coverage
    def refresh(state):
        if model=='mesh_unshielded':return torch.zeros((len(state[0]),len(pipe.idx)),device=state[0].device,dtype=state[0].dtype)
        return pipe.refresh(state)
    class Candidate(Original):
        def enable_prescribed_wind(self,*args,**kwargs):
            nonlocal pipe
            r=super().enable_prescribed_wind(*args,**kwargs)
            if self._physics_handles_decimation or self.cfg.decimation!=10 or abs(float(self.physics_dt)-.002)>1e-7:raise RuntimeError('Unexpected physics rate')
            if list(self._robot.body_names)!=list(z['body_names']):raise RuntimeError('Body order mismatch')
            keys=('wind_rho','wind_reference_height_m','wind_shear_exponent','wind_shear_min_height_m','wind_pressure_coefficient','wind_max_force_n')
            if [float(getattr(self.cfg,k)) for k in keys]!=[1.225,10.,.14,.25,1.,0.]:raise RuntimeError('Unexpected wind parameters')
            if not self.cfg.wind_enable or self.cfg.wind_field!='uniform' or self.cfg.wind_model!='panels':raise RuntimeError('Expected prescribed legacy panels')
            if pipe is None:pipe=Pipeline(h,local,z,self.device,a.grid,a.mode)
            self._schedule=Schedule();self._k=0;self._D=None;self._held=None;self._record=dict(model=model,gust_fraction=gust,heading=float(self._prescribed_wind['heading_deg']),refreshes=0,pressure_updates=0,holds=0,reset_batches=0,reset_envs=0,post_reset_refreshes=0,temporal_checks=[],step_ms=[],falls=0,timeouts=0,stale_cache_uses=0);self._pending_reset=False;self._forced_ids=None;self._record['forced_resets']=[];self._record['composer_checks']=[];self._record['candidate_writes']=0;cases.append(self._record)
            if not composer_contract:
                composer=self._robot.instantaneous_wrench_composer
                composer_contract['class']=str(type(composer))
                for name in ('set_forces_and_torques_index','write_data_to_sim','reset','compose'):
                    method=getattr(composer,name,None)
                    if method is None:continue
                    info={'doc':inspect.getdoc(method)}
                    for key,func in [('signature',inspect.signature),('source',inspect.getsource)]:
                        try:info[key]=str(func(method))
                        except (TypeError,OSError,ValueError) as exc:info[key+'_error']=str(exc)
                    composer_contract[name]=info
            return r
        def _reset_idx(self,env_ids):
            result=super()._reset_idx(env_ids)
            if hasattr(self,'_schedule'):
                ids=torch.arange(self.num_envs,device=self.device)[env_ids] if isinstance(env_ids,slice) else tensor(env_ids)
                actual=ids.long().flatten().cpu().tolist();count=len(actual)
                if self._forced_ids is not None:
                    self._forced_ids['observed_reset_ids'].extend(actual)
                if count:
                    self._schedule.invalidate();self._D=None;self._held=None;self._pending_reset=True;self._record['reset_batches']+=1;self._record['reset_envs']+=count
                    ids=ids.to(device=self.device,dtype=torch.int32)
                    self._robot.instantaneous_wrench_composer.reset(env_ids=ids)
                    self._forces[ids.long()]=0;self._torques[ids.long()]=0
            return result
        def _state(self):
            d=self._robot.data
            p,q,c,v,w=[tensor(getattr(d,n)) for n in ('body_link_pos_w','body_link_quat_w','body_com_pos_w','body_com_lin_vel_w','body_com_ang_vel_w')]
            u=tensor(self.wind_world);o=tensor(self.scene.env_origins)
            if not all(bool(torch.isfinite(t).all()) for t in (p,q,c,v,w,u,o)) or bool((torch.linalg.vector_norm(q,dim=-1)<1e-8).any()):raise RuntimeError('Invalid live state')
            return p,quat_matrix(q),c,v,w,u,o
        def _apply_wind(self):
            # Initialization remains legacy; after prescribed setup use candidate ONLY.
            if not hasattr(self,'_schedule'):return super()._apply_wind()
            if not self.cfg.wind_enable:raise RuntimeError('Pilot requires wind enabled')
            rec=self._record;j=self._schedule.j;action=self._schedule.action();check=self._k in samples
            state=self._state() if action!='hold' or check else None
            if self._pending_reset:
                if action!='refresh':rec['stale_cache_uses']+=1;raise RuntimeError('Stale cache after reset')
                if self._D is not None or self._held is not None:raise RuntimeError('Reset retained cache')
                rec['post_reset_refreshes']+=1;self._pending_reset=False
                if self._forced_ids is not None and self._k==self._forced_ids['step']+1:
                    self._forced_ids['fresh_after_reset']=True
            if action=='refresh':
                self._D=refresh(state)
                if not bool(torch.isfinite(self._D).all() and (self._D>=0).all() and (self._D<=pipe.beta+1e-6).all()):raise RuntimeError('Invalid cached deficit')
                self._held=pipe.pressure(state,self._D);rec['refreshes']+=1
            elif action=='pressure':
                if self._D is None:raise RuntimeError('Missing deficit cache')
                self._held=pipe.pressure(state,self._D);rec['pressure_updates']+=1
            else:rec['holds']+=1
            if self._held is None:raise RuntimeError('Missing held wrench')
            if action!='hold' and not all(bool(torch.isfinite(t).all()) for t in self._held):raise RuntimeError('Invalid cached wrench')
            if check:
                p,R,c,v,w,u,o=state
                fresh=refresh(state);F,M=pipe.pressure(state,fresh);G,N=self._held
                if not all(bool(torch.isfinite(t).all()) for t in (F,M,G,N,fresh,self._D)):raise RuntimeError('Nonfinite candidate')
                if not bool((fresh>=0).all() and (fresh<=pipe.beta+1e-6).all()):raise RuntimeError('Deficit outside bounds')
                err=errors(F,M,G,N,c,p,o);row={k:float(t.max()) for k,t in err.items()};row.update(step=self._k,substep=j,action=action);rec['temporal_checks'].append(row)
            # Store the applied forces for evaluator telemetry, then SET, never ADD.
            F,M=self._held
            self._forces.copy_(F);self._torques.copy_(M)
            composer=self._robot.instantaneous_wrench_composer
            composer.set_forces_and_torques_index(forces=self._forces.contiguous(),torques=self._torques.contiguous(),positions=None,is_global=True)
            rec['candidate_writes']+=1
            if check:
                wp.synchronize_device(str(self.device))
                def buf(name):
                    x=getattr(composer,name)
                    x=tensor(x)
                    if not isinstance(x,torch.Tensor):x=wp.to_torch(x)
                    if x.numel()!=F.numel():raise RuntimeError('Unexpected composer buffer '+name)
                    return x.reshape_as(F)
                # Distinguish at-COM global force from the separate point-force buffer.
                # This is an input-buffer test, not a solver response test.
                f=buf('_global_force_at_com_w');m=buf('_global_torque_w')
                row=dict(step=self._k,substep=j,force_max_abs_n=float((f-F).abs().max()),moment_max_abs_nm=float((m-M).abs().max()),other_buffer_max_abs=max(float(buf(n).abs().max()) for n in ('_global_force_w','_local_force_b','_local_torque_b')))
                row['pass']=all(np.isfinite(row[n]) and row[n]<=1e-5 for n in ('force_max_abs_n','moment_max_abs_nm','other_buffer_max_abs'))
                rec['composer_checks'].append(row)
                if not row['pass']:raise RuntimeError('Composer input contract mismatch: '+str(row))
        def step(self,action):
            if not hasattr(self,'_schedule'):return super().step(action)
            self._schedule.begin();torch.cuda.synchronize(self.device);t=time.perf_counter();out=super().step(action);torch.cuda.synchronize(self.device);ms=(time.perf_counter()-t)*1000;self._schedule.end()
            if self._k>=a.warmup and self._k not in samples:self._record['step_ms'].append(ms)
            self._record['falls']+=int(out[2].sum());self._record['timeouts']+=int(out[3].sum());self._k+=1
            return out
    argv=sys.argv[:]
    try:
        spec=importlib.util.spec_from_file_location('_g1_matched_evaluator',ev);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        mod.__file__=str(a.output.resolve().parent/'candidate_evaluator.py')
        outbase=Path(mod.__file__).parent/'runs'/'pure_sac'/'evaluation'
        for model in ('mesh_wake',):
            envmod.G1WindSACEnv=Original if model=='legacy_boxes' else Candidate
            for gust in a.gust_fractions:
                for hd in a.headings:
                    before=set(outbase.iterdir()) if outbase.exists() else set();n0=len(cases)
                    sys.argv=[str(ev),'--checkpoint',str(ck),'--wind_speeds',str(a.wind_speed),'--num_envs',str(a.num_envs),'--steps',str(a.steps),'--seed',str(a.seed),'--heading_deg',str(hd),'--gust_fraction',str(gust),'--heading_gain','1.5','--longitudinal_feedback','--pi_max_correction',str(a.pi_limit)]
                    if a.video and model=='mesh_wake' and gust==a.gust_fractions[-1] and hd==a.headings[0]:sys.argv+=['--video','--video_at_wind',str(a.wind_speed),'--video_length',str(a.steps)]
                    print('[MATCHED]',model,gust,hd,flush=True);mod.main()
                    new=set(outbase.iterdir())-before
                    if len(new)!=1:raise RuntimeError('Expected one new evaluator run: '+str(new))
                    out=new.pop();case=out/f'sac_wind_{a.wind_speed:g}mps'
                    summary=json.loads((case/'summary.json').read_text())
                    with (case/'rollouts.csv').open(newline='') as f:rr=list(csv.DictReader(f))
                    if len(rr)!=a.num_envs or {int(r['env_id']) for r in rr}!=set(range(a.num_envs)) or abs(summary['horizon_s']-20)>1e-5:raise RuntimeError('Unexpected evaluation horizon or IDs')
                    numeric=('net_forward_m','mean_abs_heading_error_deg','forward_mps','rmse_mps','world_velocity_rmse_mps','final_lateral_m','mean_pelvis_height_m')
                    if any(not math.isfinite(float(r[k])) for r in rr for k in numeric):raise RuntimeError('Nonfinite rollout metric')
                    for r in rr:
                        v=lambda k:float(r[k])
                        r['strict_success']=int(v('directional_success')==1 and v('survived_horizon')==1 and v('fall')==0 and 8-1e-6<=v('net_forward_m')<=12+1e-6 and abs(v('final_lateral_m'))<=.5 and v('mean_abs_heading_error_deg')<=10 and v('rmse_mps')<=.25 and v('world_velocity_rmse_mps')<=.25 and v('forward_mps')>=.4 and v('mean_pelvis_height_m')>=.65)
                    nstrict=sum(r['strict_success'] for r in rr);nsurv=sum(int(r['survived_horizon']) for r in rr);nfall=sum(int(r['fall']) for r in rr)
                    if summary['survived']!=nsurv or summary['falls']!=nfall:raise RuntimeError('Rollout counts disagree with summary')
                    row=dict(model=model,gust_fraction=gust,heading=hd,seed=a.seed,run_dir=str(out),summary=summary,rollouts=rr,strict_successes=nstrict,strict_success_fraction=nstrict/a.num_envs,condition_pass=nstrict/a.num_envs>=.85 and nsurv/a.num_envs>=.95 and summary['crossing_step_fraction']==0)
                    if model!='legacy_boxes':
                        if len(cases)!=n0+1:raise RuntimeError('Missing candidate case')
                        cases[-1]['run_dir']=str(out)
                    elif len(cases)!=n0:raise RuntimeError('Legacy case incorrectly used candidate')
                    meta=json.loads((out/'experiment.json').read_text());meta['aero_model']=model;meta['aero_audit_hashes']=hashes;meta['aero_script_sha256']=digest(Path(__file__));meta['shielding_hz']=100;meta['pressure_hz']=300;meta['pressure_schedule_substeps']=[0,2,4,5,7,9];meta['audit_pi_limit_mps']=a.pi_limit;meta['wake_beta']=pipe.beta if model=='mesh_wake' else 0.;(out/'experiment.json').write_text(json.dumps(meta,indent=2))
                    results.append(row)
    finally:envmod.G1WindSACEnv=Original;sys.argv=argv
    if len(cases)!=len(a.headings)*len(a.gust_fractions) or len(results)!=len(a.headings)*len(a.gust_fractions):raise RuntimeError('Missing cases')
    for c in cases:
        times=c.pop('step_ms');c['candidate_step_mean_ms']=float(np.mean(times)) if times else None;c['candidate_step_p95_ms']=float(np.percentile(times,95)) if times else None
        c['max_temporal_errors']={k:max(r[k] for r in c['temporal_checks']) for k in ('force_abs_n','moment_abs_nm','net_force_error','net_moment_error','body_force_error','body_ground_moment_error')}
        expected_pairs={(k,j) for k in samples for j in range(10)}
        c['composer_pass']=len(c['composer_checks'])==len(c['temporal_checks'])==len(expected_pairs) and {(r['step'],r['substep']) for r in c['composer_checks']}==expected_pairs and {(r['step'],r['substep']) for r in c['temporal_checks']}==expected_pairs and all(r['pass'] for r in c['composer_checks'])
        c['schedule_pass']=c['candidate_writes']==10*a.steps and c['refreshes']==2*a.steps and c['pressure_updates']==4*a.steps and c['holds']==4*a.steps and c['stale_cache_uses']==0
        c['temporal_pass']=max(c['max_temporal_errors'][k] for k in ('net_force_error','net_moment_error','body_force_error','body_ground_moment_error'))<=.05
        c['temporal_failures']=[r for r in c['temporal_checks'] if max(r[k] for k in ('net_force_error','net_moment_error','body_force_error','body_ground_moment_error'))>.05]
        c['sampled_schedule_pass']=all(r['action']==('refresh' if r['substep'] in (0,5) else 'pressure' if r['substep'] in (2,4,7,9) else 'hold') for r in c['temporal_checks'])
        c['natural_resets_only']=not c['forced_resets']
        c['pass_sampled']=all(c[k] for k in ('composer_pass','schedule_pass','temporal_pass','sampled_schedule_pass','natural_resets_only'))
    if hashes!={k:digest(v) for k,v in paths.items()}:raise RuntimeError('Input changed during pilot')
    totals={}
    for name in ('mesh_wake',):
        rr=[r for r in results if r['model']==name];n=len(rr)*a.num_envs;success=sum(r['strict_successes'] for r in rr);surv=sum(r['summary']['survived'] for r in rr)
        totals[name]=dict(rollouts=n,strict_successes=success,strict_success_fraction=success/n,survived=surv,falls=sum(r['summary']['falls'] for r in rr),all_conditions_pass=all(r['condition_pass'] for r in rr),pilot_locomotion_pass=success/n>=.95 and all(r['condition_pass'] for r in rr))
    result=dict(note='Wake-only one-seed 20-second first-episode schedule validation. No forced resets or policy updates. Wake refresh at substeps 0,5; pressure additionally at 2,4,7,9 (300 Hz average, irregular). Candidate temporal accuracy sampled against fresh same-model calculations, with all first 50 control steps sampled. Solver response and physical calibration not independently validated.',hashes=hashes,settings=vars(a),sampled_control_steps=sorted(samples),wake_beta=pipe.beta,wake_recovery=pipe.recovery,pressure_panels=4502,shielding_hz=100,pressure_hz=300,pressure_schedule_substeps=[0,2,4,5,7,9],physics_hz=500,script_sha256=digest(Path(__file__)),max_grid_used=pipe.max_grid,cases=cases,evaluations=results,totals=totals,pass_sampled=all(c['pass_sampled'] for c in cases),pass_all=all(c['pass_sampled'] for c in cases) and all(r['pilot_locomotion_pass'] for r in totals.values()))
    with a.output.open('x') as f:json.dump(result,f,indent=2,default=str,allow_nan=False)
    print('Saved',a.output,'sampled pass:',result['pass_sampled'],flush=True)
if __name__=='__main__':main()

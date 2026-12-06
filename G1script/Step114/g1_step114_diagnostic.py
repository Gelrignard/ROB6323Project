#!/usr/bin/env python3
"""Step113: DIAL-based SAC command-space pilot, derived from frozen Step111. No training."""
import argparse, csv, hashlib, json, math, os, shutil, subprocess, zipfile
from pathlib import Path
from datetime import datetime
import numpy as np

EXPECTED='42a6a885ad1c459939157a5ce076197ca9be46e6beaef9e198e7508ff47e42f5'
TERMS=['base_lin_vel','base_ang_vel','projected_gravity','velocity_commands','joint_pos','joint_vel','actions']
SIZES=[3,3,3,3,29,29,14]
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def require(cond,msg):
    if not cond:raise RuntimeError(msg)
class Feedback:
    def __init__(self,x,y):
        self.previous=x;self.y0=y;self.filtered=.5;self.integral=0.;self.correction=0.;self.age=0.
    def update(self,x,y,yaw,dt=.02):
        raw=(x-self.previous)/dt;self.previous=x;self.age+=dt
        self.filtered+=-math.expm1(-dt/.4)*(raw-self.filtered)
        if self.age>=.5-1e-6:
            e=.5-self.filtered;lim=.35
            i=float(np.clip(self.integral+.375*e*dt,-lim,lim));u=.75*e+i
            if not ((u>lim and e>0) or (u< -lim and e<0)):self.integral=i
            target=np.clip(.75*e+self.integral,-lim,lim)
            self.correction=float(np.clip(self.correction+np.clip(target-self.correction,-.30*dt,.30*dt),-lim,lim))
        v=.5+self.correction;w=float(np.clip(-.5*(y-self.y0),-.25,.25))
        c,s=math.cos(yaw),math.sin(yaw)
        return np.array([c*v+s*w,-s*v+c*w,np.clip(-1.5*yaw,-.8,.8)],np.float32)
def obs_frame(R,vel,q,dq,default,cmd,last,terms,rng,noise):
    parts=[R.T@vel[3:],R.T@vel[:3],R.T@np.array([0.,0.,-1.]),cmd,q-default,dq,last]
    out=[]
    for name,n,p in zip(TERMS,SIZES,parts):
        p=np.asarray(p,dtype=np.float32).copy();require(p.shape==(n,),name+' size')
        config=terms[name];require(config['clip'] is None and config['scale'] is None and config['modifiers'] is None,name+' unsupported transform')
        spec=config['noise']
        if noise and spec:
            require(spec['operation']=='add' and spec['func'].endswith(':uniform_noise'),name+' noise')
            p+=rng.uniform(spec['n_min'],spec['n_max'],n).astype(np.float32)
        out.append(p)
    return np.concatenate(out)

def create_aero(root, scripts, contract, device):
    import importlib.util, sys
    from types import SimpleNamespace
    import torch
    import warp as wp
    require(torch.cuda.is_available(), 'CUDA Torch required for original mesh wake')
    a=SimpleNamespace(shielding_beta=.35)
    p={
      'helper': (scripts/'audit_g1_dynamic_wake_v2.py','92d1e3a9bd46fb98782249cd58d82c5b5a6aea5f1c66640487e1ce139376cf3b'),
      'archive': (root/'Shielding eval/g1_mesh_audit_20261130_113428_339661.zip','acb7f94bc776e93a7a28758593b56e61f9d955457726b906d906e88dcfb51c24'),
      'fixture': (scripts/'g1_wake_gpu_fixture.npz','44db8c2981bf2780e058a96df69644d512c6b3f2b63a1bd2c1d53c015802a8cf'),
      'wake_impl': (scripts/'g1_adaptive_gpu_wake.py','14bc0a4fb801aa5afae2d938216f50facc768b665cf3fbd01b62f4e9ce6da287'),
      'gpu_impl': (scripts/'g1_gpu_surface_fp32_pilot.py','af31b33d0224f64bbe3ee924f32f5726a9b12603ab149f7de1813e369441f477'),
      'ray_impl': (scripts/'g1_local_flow_ray_stratified.py','8cc0f768f819877ca2e75b9e00b2762b16e51b8098b8a72979ff09ce805e29d2'),
      'reduced_impl': (scripts/'g1_reduced_surface_audit.py','79505e5dcc33cee4842f2149a600f9944a45c2317624a52104125d8b910ae568'),
      'paired_impl': (scripts/'g1_paired_surface_holdout.py','e29b299d769da5d2f200c2680e14aa3328803acda92cb416f0313b64fb49f762'),
      'wake_json': (root/'Shielding eval/g1_adaptive_gpu_wake.json','c2672b91ffa6bce6a7d50e45ae2c2389b5582b05800fdb8de3c77a8dfb2004ef'),
      'adaptive_json': (root/'Shielding eval/g1_adaptive_surface_gpu.json','d7adaf0b526858300a35cac34555ce8f2fb87ba590da38457f4e4c70b1d1d5ba')}
    for k,(path,digest) in p.items():require(path.is_file() and sha(path)==digest,'Missing/changed aerodynamic dependency: '+str(path))
    sys.path.insert(0,str(scripts));sys.path.insert(0,str(root))
    def load(k,name):
        spec=importlib.util.spec_from_file_location(name,p[k][0]);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
    h=load('helper','_wake_training_helper');_,_,local,_=h.load(p['archive'][0]);z=dict(np.load(p['fixture'][0],allow_pickle=False))
    require(list(z['body_names'])==contract['body_names'],'wake body order mismatch')
    require(math.isclose(float(z['beta']),.35,abs_tol=1e-7) and math.isclose(float(z['recovery']),3.,abs_tol=1e-7),'wake constants')
    gate=json.loads(p['wake_json'][0].read_text());ad=json.loads(p['adaptive_json'][0].read_text());require(gate['development_pass'] and gate['samples_total']==139264 and gate['selected_budgets']==ad['selected_budgets'],'wake budget mismatch')
    impl=load('wake_impl','live_wake_impl');gpu=load('gpu_impl','live_gpu_impl');gpu.wp=wp;ray=load('ray_impl','live_ray_impl');red=load('reduced_impl','live_reduced_impl');pair=load('paired_impl','live_paired_impl')
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_float32_matmul_precision('highest');wp.init()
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
            args=[wp.from_torch(pp,dtype=wp.vec3),wp.from_torch(rr,dtype=wp.mat33)]+[wp.from_torch(x,dtype=wp.vec3) for x in (cc,vv,ww,uu,oo)]+[wp.from_torch(bb,dtype=wp.mat33),wp.from_torch(lo),wp.from_torch(d.reshape(-1)),self.wd,wp.from_torch(bet),wp.from_torch(sizes),ny,nz,30,self.rec,0.0]
            outw=wp.zeros((E*30,6),dtype=wp.float32,device=dev);counts=wp.zeros((E*30,2),dtype=wp.int32,device=dev);torch.cuda.synchronize(dev)
            wp.launch(self.kernel,dim=(E,N),inputs=geom+args+[0,outw,counts],device=dev);wp.synchronize_device(dev)
            y=wp.to_torch(outw).reshape(E,30,6);return y[...,:3].contiguous(),y[...,3:].contiguous()
        def cpu_reference(self,state):
            s=tuple(x[0].detach().cpu().numpy().astype(np.float64) for x in state)
            p,R,c,v,w,u,o=s;anchor=p[0].copy();s=(p-anchor,R,c-anchor,v,w,u,o-anchor)
            setup=h.setup(local,self.names,*[s[j] for j in (0,1,2,3,5,6)],10.,0.0,.25,.0025)
            F,M,_=red.run(self.kr,self.trees,self.full,self.names,s,self.width,setup,self.beta,self.rec)
            return np.concatenate([F,M],-1)
    return LivePipeline(device), {k:v[1] for k,v in p.items()}

class WindTrace:
    def __init__(self,steps,maximum,rate,heading,gust,seed):
        t=np.arange(steps)*.02;self.nominal=np.full(steps,maximum,dtype=float);self.actual=self.nominal.copy();rng=np.random.default_rng(seed);x=0.;a=math.exp(-.02/.8)
        if gust:
            for k,n in enumerate(self.nominal):
                x=a*x+.15*math.sqrt(1-a*a)*rng.normal();self.actual[k]=np.clip(n*(1+x),0,maximum)
        th=math.radians(heading);self.vector=self.actual[:,None]*np.array([0.,1.,0.])[None,:]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof');ap.add_argument('--prepared',type=Path,required=True);ap.add_argument('--seconds',type=float,default=20.);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--noise',action='store_true');ap.add_argument('--random-reset',action='store_true');ap.add_argument('--no-video',action='store_true');ap.add_argument('--friction',type=float,default=.6);ap.add_argument('--dry-run',action='store_true');ap.add_argument('--max-wind',type=float,default=10.);ap.add_argument('--ramp-rate',type=float,default=1.);ap.add_argument('--heading',type=int,choices=[0,90,180,270],default=180);ap.add_argument('--gust',action='store_true');ap.add_argument('--device',default='cuda:0');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--actor-only',action='store_true');ap.add_argument("--prediction-mode",choices=["bypass","observer","oracle_torso","oracle_distributed"],required=True);a=ap.parse_args();require(not a.actor_only,'Step113 requires baseline feedback')
    require(a.seconds==10 and a.heading==90 and not a.gust and not a.noise and not a.random_reset,'official protocol: 10 seconds, +Y, steady, deterministic reset')
    require(not a.out.exists(),'output directory already exists')
    require(a.seconds>0 and 0<a.friction<=2 and 0<=a.max_wind<=70 and a.ramp_rate>0,'invalid settings')
    os.environ.setdefault('MUJOCO_GL','egl')
    import mujoco as mj
    import torch
    torch.set_num_threads(1)
    p=a.prepared.resolve();c=json.loads((p/'isaac_contract.json').read_text());e=json.loads((p/'actor_export.json').read_text());m0=json.loads((p/'mujoco_model.json').read_text());xml=a.root/'robot_assets/g1.xml';actor_path=p/'actor_step81.ts'
    require(e['checkpoint_sha256']==EXPECTED and sha(actor_path)==e['actor_file_sha256'],'actor identity mismatch')
    require(sha(xml)==m0['xml_sha256'],'MJCF identity mismatch')
    require(c['actor_input']==336 and c['actor_output']==14 and c['history_len']==4 and c['observation_dim']==84 and c['dt']==.002 and c['decimation']==10 and c['action_scale']==.5,'interface mismatch')
    require(e['history']['flattened_frame_ids']==[4.,3.,2.,1.],'history order mismatch')
    require(list(k for k in c['observation_terms'] if k in TERMS)==TERMS,'observation order mismatch')
    actor=torch.jit.load(str(actor_path),map_location='cpu').eval()
    z=np.load(p/'actor_test_vectors.npz',allow_pickle=False)
    with torch.inference_mode():pred=actor(torch.from_numpy(z['observation']).float()).numpy()
    error=float(np.max(np.abs(pred-z['action'])));require(error<=1e-5,'actor inference mismatch')
    spec=mj.MjSpec.from_file(str(xml));spec.worldbody.add_geom(name='sim2sim_ground',type=mj.mjtGeom.mjGEOM_PLANE,size=[0,0,.1],rgba=[.48,.50,.53,1],friction=[a.friction,.005,.0001],contype=1,conaffinity=1)
    m=spec.compile();m.opt.timestep=.002
    require((m.nq,m.nv,m.nu)==(36,35,29),'unexpected model dimensions')
    require(abs(float(m.body_mass.sum())-c['mass_kg'])<1e-4,'mass mismatch')
    names=c['joint_names'];active=c['action_joint_names'];require(len(names)==29 and len(active)==14 and len(set(names))==29 and set(active)<=set(names),'joint names')
    qids=[];vids=[];aids=[];defaults=[];limits=[]
    for n in names:
        j=mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,n);require(j>=0 and m.jnt_type[j]==mj.mjtJoint.mjJNT_HINGE,n+' joint')
        qids.append(int(m.jnt_qposadr[j]));v=int(m.jnt_dofadr[j]);vids.append(v)
        ids=np.flatnonzero((m.actuator_trntype==mj.mjtTrn.mjTRN_JOINT)&(m.actuator_trnid[:,0]==j));require(len(ids)==1,n+' actuator');i=int(ids[0]);aids.append(i)
        cfg=c['actuators'][n];kp=float(cfg['stiffness']);kd=float(cfg['damping']);limit=float(cfg['joint_effort_limit']);require(limit>0,n+' limit')
        require(np.allclose(m.actuator_gear[i],[1,0,0,0,0,0]),n+' gear')
        require(m.actuator_gaintype[i]==mj.mjtGain.mjGAIN_FIXED and m.actuator_biastype[i]==mj.mjtBias.mjBIAS_AFFINE and m.actuator_dyntype[i]==mj.mjtDyn.mjDYN_NONE,n+' position actuator type')
        m.actuator_gainprm[i,:]=0;m.actuator_gainprm[i,0]=kp;m.actuator_biasprm[i,:]=0;m.actuator_biasprm[i,1]=-kp;m.actuator_biasprm[i,2]=-kd
        m.actuator_forcelimited[i]=1;m.actuator_forcerange[i]=[-limit,limit];m.actuator_ctrllimited[i]=0
        m.dof_damping[v]=float(cfg['viscous_friction']);m.dof_armature[v]=float(cfg['armature']);m.dof_frictionloss[v]=float(cfg['friction'])
        defaults.append(float(c['default_joint_pos'][n]));limits.append(limit)
    qids=np.array(qids);vids=np.array(vids);aids=np.array(aids);defaults=np.array(defaults);limits=np.array(limits);act=np.array([names.index(n) for n in active]);require(len(set(aids))==29,'actuator mapping duplicated')
    for i in range(m.ngeom):
        if m.geom_contype[i] or m.geom_conaffinity[i]:m.geom_friction[i,0]=a.friction
    b=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'pelvis');require(b>0,'pelvis missing');free=np.flatnonzero(m.jnt_type==mj.mjtJoint.mjJNT_FREE);require(len(free)==1,'free joint');j=int(free[0]);qa=int(m.jnt_qposadr[j]);va=int(m.jnt_dofadr[j]);require(qa==0 and va==0,'free joint addressing')
    d=mj.MjData(m);mj.mj_resetData(m,d);d.qpos[:3]=c['init_state']['pos'];q=c['init_state']['rot'];d.qpos[3:7]=[q[3],*q[:3]];d.qpos[qids]=defaults;d.qvel[:]=0.;d.ctrl[aids]=defaults
    rng=np.random.default_rng(a.seed)
    if a.random_reset:
        d.qpos[:2]+=rng.uniform(-.5,.5,2);d.qvel[:6]=rng.uniform(-.5,.5,6)
    mj.mj_forward(m,d)
    # mj_jacBodyCom uses the pelvis COM, not the whole-robot subtree COM.
    jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv))
    def state():
        R=d.xmat[b].reshape(3,3).copy();mj.mj_jacBodyCom(m,d,jp,jr,b);vel=np.r_[jr@d.qvel,jp@d.qvel];yaw=math.atan2(R[1,0],R[0,0]);return R,vel,yaw
    initial=d.xpos[b].copy();fb=Feedback(*initial[:2]);cmd=np.array([.5,0,0],np.float32);last=np.zeros(14,np.float32)
    def observation():
        R,vel,_=state();return obs_frame(R,vel,d.qpos[qids],d.qvel[vids],defaults,cmd,last,c['observation_terms'],rng,a.noise)
    hist=np.repeat(observation()[None,:],4,axis=0);require(hist.shape==(4,84),'history shape')
    pipe, aero_hashes=create_aero(a.root,a.root/'G1script',c,a.device)
    body_ids=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,n) for n in pipe.names]);require(len(body_ids)==30 and len(set(body_ids))==30 and np.all(body_ids>0),'aero body IDs')
    trace=WindTrace(round(a.seconds/.02),a.max_wind,a.ramp_rate,a.heading,a.gust,a.seed)
    def aero_state(wind):
        # Body-link frame origins and orientations; velocities at inertial COM.
        P=d.xpos[body_ids].copy();R=d.xmat[body_ids].reshape(30,3,3).copy();C=d.xipos[body_ids].copy();V=np.empty((30,3));W=np.empty((30,3))
        for i,bid in enumerate(body_ids):
            mj.mj_jacBodyCom(m,d,jp,jr,int(bid));V[i]=jp@d.qvel;W[i]=jr@d.qvel
        return tuple(torch.as_tensor(x[None],dtype=torch.float32,device=a.device).contiguous() for x in (P,R,C,V,W,np.asarray(wind),np.zeros(3)))
    def wind_load(wind,compare=False):
        st=aero_state(wind);prepared=pipe.prepare(st);full=np.linalg.norm(wind)<=2.;F,M=pipe.pressure(prepared,full=full)
        f=F[0].cpu().numpy().copy();moment=M[0].cpu().numpy().copy();require(np.isfinite(f).all() and np.isfinite(moment).all(),'nonfinite aerodynamic wrench')
        if compare:
            G,N=pipe.pressure(prepared,full=True);g=G[0].cpu().numpy();n=N[0].cpu().numpy();print('INITIAL FORCE CHECK',json.dumps(dict(net_force_n=float(np.linalg.norm(f.sum(0))),full_net_force_n=float(np.linalg.norm(g.sum(0))),body_force_relative=float(np.linalg.norm(f-g)/max(np.linalg.norm(g),1e-12)),body_moment_relative=float(np.linalg.norm(moment-n)/max(np.linalg.norm(n),1e-12)))),flush=True)
        # MuJoCo xfrc_applied is world-frame Cartesian force and torque at the body COM.
        d.xfrc_applied[:]=0.;d.xfrc_applied[body_ids,:3]=f;d.xfrc_applied[body_ids,3:]=moment
        return f.sum(0),moment.sum(0)
    angle=math.radians(a.heading);wind_load(np.array([0.,a.max_wind,0.]),compare=True);mj.mj_forward(m,d)
    settings=dict(checkpoint_sha256=EXPECTED,actor_sha256=e['actor_file_sha256'],xml_sha256=m0['xml_sha256'],actor_parity_max_abs=error,mujoco_version=mj.__version__,duration_s=a.seconds,seed=a.seed,noise=a.noise,random_reset=a.random_reset,friction=a.friction,physics_dt=.002,control_dt=.02,controlled_joints=active,held_joints=[n for n in names if n not in active],mass_kg=float(m.body_mass.sum()),fall_definition='pelvis below 0.45 m; torso contact cannot be reproduced by source collision mesh',uniform_ambient_wind_mps=a.max_wind,heading_deg=a.heading,gust=a.gust,aerodynamics='original Step79 mesh wake, 500 Hz, 30 bodies',aero_hashes=aero_hashes,note='Native SAC mesh-wake aerodynamics, uniform ambient field, MuJoCo transfer; not identical robot dynamics or aerodynamic model to PPO/MPC.')
    print(json.dumps(settings,indent=2),flush=True)
    if a.dry_run:return
    out=a.out;out.mkdir(parents=True)
    settings.update(hybrid_pilot=True,hybrid_horizon_s=.20,hybrid_replan_hz=10,hybrid_samples=6,hybrid_iterations=2,hybrid_force_observer='equivalent horizontal torso push from motion; no true wind input',hybrid_command_correction_limits=[.15,.30],hybrid_prediction='full articulated MuJoCo with 3 horizontal force probes; not distributed aero',protocol='ROB6323Project 30da2b5e17e4d6a4833903581e25b8d37c946c83 crosswind',wind_profile='uniform; shear exponent 0',wind_direction='toward world +Y',controller='SAC + feedback + DIAL command correction',fall_definition='pelvis below 0.45 m or body tilt >= 60 deg',nominal_command_mps=.5,source_sha256=sha(Path(__file__)))
    settings['prediction_mode']=a.prediction_mode
    settings['oracle_access']=a.prediction_mode.startswith('oracle_')
    settings['controller']='SAC + feedback' if a.prediction_mode=='bypass' else 'SAC + DIAL diagnostic '+a.prediction_mode
    settings['hybrid_prediction']='Step114 diagnostic: '+a.prediction_mode+'; oracle uses latest sampled plant wrench, frozen in world axes over horizon; same lateral uncertainty offsets'
    settings['hybrid_force_observer']='Original motion observer retained for uncertainty radius; oracle modes additionally access plant wrench'
    settings['hybrid_dependencies']={n:sha(Path(__file__).parent/n) for n in ['g1_step113_hybrid.py','g1_step113_dial.py','g1_step113_observer.py']}
    (out/'configuration.json').write_text(json.dumps(settings,indent=2));print('OUTPUT',out,flush=True)
    from g1_step113_hybrid import Hybrid,snapshot
    hybrid=Hybrid(mj,m,actor,torch,b,qids,vids,aids,defaults,act,c['observation_terms'],obs_frame,a.seed,a.prediction_mode)
    renderer=encoder=None;video_error=None;frames=0
    try:import cv2
    except ImportError:cv2=None
    if not a.no_video:
        try:
            require(shutil.which('ffmpeg'),'ffmpeg missing');m.vis.global_.offwidth=1920;m.vis.global_.offheight=1080
            renderer=mj.Renderer(m,height=1080,width=1920);cam=mj.MjvCamera();cam.distance=2.65;cam.azimuth=135;cam.elevation=-15
            encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','50','-i','-','-an','-c:v','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'wind_1080p.mp4')],stdin=subprocess.PIPE)
        except Exception as exc:
            video_error=repr(exc);print('VIDEO UNAVAILABLE; continuing telemetry:',video_error,flush=True)
            if renderer:renderer.close()
            renderer=None
    rows=[];inputs=[];actions=[];states=[];wind_rows=[];fall=None;runtime_error=None
    contact_rows=[];feet=[mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,n) for n in ('left_foot','right_foot')];floor=mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,'sim2sim_ground')
    require(min(feet+[floor])>=0 and len(set(feet+[floor]))==3,'foot/ground mapping')
    jc=np.zeros((3,m.nv));cf=np.zeros(6);loaded_previous=[None,None];lifted=[False,False];landings=[0,0]
    def record_contacts():
        com=d.subtree_com[b].copy();mj.mj_jacSubtreeCom(m,d,jc,b);cv=jc@d.qvel
        require(np.isfinite(com).all() and np.isfinite(cv).all() and com[2]>0,'invalid CoM')
        points=[];loaded=[False,False]
        for i in range(d.ncon):
            ct=d.contact[i];g1,g2=int(ct.geom1),int(ct.geom2)
            other=g2 if g1==floor else g1 if g2==floor else -1
            if other not in feet:continue
            mj.mj_contactForce(m,d,i,cf);require(np.isfinite(cf).all(),'invalid contact force')
            if cf[0]>1.:
                points.append([float(ct.pos[0]),float(ct.pos[1])]);loaded[feet.index(other)]=True
        for i,now in enumerate(loaded):
            if loaded_previous[i] is True and not now:lifted[i]=True
            if loaded_previous[i] is False and now and lifted[i]:landings[i]+=1;lifted[i]=False
            loaded_previous[i]=now
        contact_rows.append([float(d.time),float(d.xpos[b,0]),float(d.xpos[b,1]),*com,*cv[:2],json.dumps(points,separators=(',',':')),*[int(x) for x in loaded]])
    record_contacts()
    try:
        with torch.inference_mode():
            for k in range(round(a.seconds/.02)):
                base_cmd=cmd.copy();cmd=hybrid.choose(k,d,hist,fb,base_cmd);hist[0,9:12]=cmd
                prev=snapshot(d)
                flat=hist.reshape(1,336).copy();action=actor(torch.from_numpy(flat)).numpy()[0];require(action.shape==(14,) and np.isfinite(action).all() and np.max(np.abs(action))<=1.00001,'invalid actor output')
                target=defaults.copy();target[act]+=.5*action;d.ctrl[aids]=target
                applied=d.ctrl.copy()
                for _ in range(10):
                    mj.mj_forward(m,d);net,net_moment=wind_load(trace.vector[k]);mj.mj_step(m,d)
                wind_rows.append([trace.nominal[k],trace.actual[k],*trace.vector[k],*net,*net_moment])
                mj.mj_forward(m,d);require(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(),'nonfinite state')
                require(abs(d.time-(k+1)*.02)<1e-7,'simulation time reset')
                require(np.max(np.abs(d.actuator_force[aids])-limits)<1e-4,'actuator force limit exceeded')
                R,vel,yaw=state();pos=d.xpos[b].copy();t=float(d.time);vx=float((pos[0]-(rows[-1][1]+initial[0] if rows else initial[0]))/.02);vy=float((pos[1]-(rows[-1][2]+initial[1] if rows else initial[1]))/.02)
                if fall is None and (pos[2]<.45 or R[2,2]<=.5):fall=t;print('FALL',t,flush=True)
                if fall is None:hybrid.update(prev,applied,d)
                record_contacts()
                rows.append([t,pos[0]-initial[0],pos[1]-initial[1],pos[2],vx,vy,math.degrees(yaw),math.degrees(math.acos(np.clip(R[2,2],-1,1))),*cmd,float(np.max(np.abs(d.actuator_force[aids]))),int(fall is not None)])
                inputs.append(flat[0]);actions.append(action.copy());states.append(np.r_[d.qpos,d.qvel]);last=action.copy();cmd=np.array([.5,0,0],np.float32) if a.actor_only else fb.update(*pos[:2],yaw);hist=np.concatenate([observation()[None,:],hist[:3]],axis=0)
                if renderer is not None:
                    try:
                        cam.lookat[:]=pos+[0,0,.12];renderer.update_scene(d,camera=cam);frame=renderer.render().copy()
                        if cv2 is not None:
                            cv2.rectangle(frame,(20,20),(755,155),(20,28,38),-1)
                            cv2.putText(frame,f'MuJoCo | {a.heading} deg | {"OU gusts" if a.gust else "steady"}',(35,55),cv2.FONT_HERSHEY_SIMPLEX,.85,(255,255,255),2,cv2.LINE_AA)
                            cv2.putText(frame,f'Uniform crosswind: {trace.actual[k]:.2f} m/s | {t:.2f} s',(35,92),cv2.FONT_HERSHEY_SIMPLEX,.8,(95,220,240),2,cv2.LINE_AA)
                            label=f'FALL at {fall:.2f} s' if fall is not None else f'Net force: {np.linalg.norm(net):.1f} N | vx: {vx:.2f} m/s'
                            cv2.putText(frame,label,(35,130),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,115,95) if fall is not None else (255,255,255),2,cv2.LINE_AA)
                        encoder.stdin.write(frame.tobytes());frames+=1
                    except Exception as exc:
                        video_error=repr(exc);print('VIDEO ERROR',video_error,flush=True);renderer.close();renderer=None
                if (k+1)%50==0:print(f't={t:.2f}s x={rows[-1][1]:.3f}m y={rows[-1][2]:.3f}m z={pos[2]:.3f}m vx={vx:.3f}m/s wind={trace.actual[k]:.2f}m/s force={np.linalg.norm(net):.1f}N',flush=True)
                if fall is not None:break
    except Exception as exc:
        runtime_error=repr(exc);print('SIMULATION ERROR',runtime_error,flush=True)
    finally:
        (out/'mpc_diagnostics.json').write_text(json.dumps(hybrid.records,indent=2,allow_nan=False))
        hybrid.close()
        if encoder:
            try:encoder.stdin.close();code=encoder.wait();require(code==0,'ffmpeg exit '+str(code))
            except Exception as exc:video_error=repr(exc)
        if renderer:renderer.close()
        cols=['time_s','forward_m','lateral_m','pelvis_height_m','world_vx_mps','world_vy_mps','yaw_deg','lean_deg','cmd_vx','cmd_vy','cmd_yaw','max_abs_actuator_force_nm','fallen']
        with (out/'telemetry.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(cols);w.writerows(rows)
        with (out/'wind.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['time_s','nominal_reference_mps','actual_reference_mps','wind_x','wind_y','wind_z','force_x_n','force_y_n','force_z_n','sum_com_torque_x_nm','sum_com_torque_y_nm','sum_com_torque_z_nm']);w.writerows([[r[0],*q] for r,q in zip(rows,wind_rows)])
        np.savez_compressed(out/'trace.npz',observation=np.asarray(inputs),action=np.asarray(actions),state=np.asarray(states),joint_names=names,action_joint_names=active)
        ar=np.asarray(rows);pre=ar[ar[:,12]==0] if len(rows) else np.empty((0,13));summary=dict(fall_time_s=fall,simulated_seconds=float(ar[-1,0]) if len(ar) else 0.,completed_without_fall=bool(fall is None and len(rows)==round(a.seconds/.02) and runtime_error is None),runtime_error=runtime_error,video_error=video_error,video_frames=frames)
        if len(pre):summary.update(forward_m=float(pre[-1,1]),lateral_m=float(pre[-1,2]),mean_world_vx_mps=float(pre[:,4].mean()),world_velocity_rmse_mps=float(np.sqrt(np.mean((pre[:,4]-.5)**2+pre[:,5]**2))),minimum_pelvis_m=float(pre[:,3].min()))
        if rows:
            wr=np.asarray(wind_rows[:len(rows)]);summary.update(peak_reference_mps=float(wr[:,1].max()),peak_net_force_n=float(np.linalg.norm(wr[:,5:8],axis=1).max()))
            if fall is not None:
                i=next(i for i,r in enumerate(rows) if r[12]);summary.update(failure_nominal_mps=float(wr[i,0]),failure_actual_mps=float(wr[i,1]))
        (out/'result.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
        with (out/'frames.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['time_s','x_m','y_m','com_x_m','com_y_m','com_z_m','com_vx_mps','com_vy_mps','loaded_contacts_xy_m','left_loaded','right_loaded']);w.writerows(contact_rows)
        elapsed=round(float(d.time),9)
        progress=float(d.xpos[b,0]-initial[0]);status='error' if runtime_error else 'passed' if fall is None and abs(elapsed-10)<1e-7 and progress>0 and min(landings)>0 else 'failed'
        reason=runtime_error or ('fall' if fall is not None else 'incomplete walk' if elapsed<10-1e-7 else 'no forward progress' if progress<=0 else 'missing bilateral landing after liftoff' if min(landings)==0 else '')
        ep=dict(method='sac_dial_'+a.prediction_mode,wind_mps=a.max_wind,episode=str(a.seed),status=status,elapsed_s=elapsed,reason=reason,forward_progress_m=progress,foot_landings=landings,controller=settings['controller'],video_error=video_error,video_frames=frames)
        (out/'episode.json').write_text(json.dumps(ep,indent=2));print('EPISODE',json.dumps(ep),flush=True)
        with zipfile.ZipFile(out/'Step114_trial_review.zip','w',zipfile.ZIP_DEFLATED) as zipf:
            for n in ['configuration.json','result.json','telemetry.csv','trace.npz','wind.csv','episode.json','frames.csv','mpc_diagnostics.json']:zipf.write(out/n,n)
        print('REVIEW:',out/'Step114_trial_review.zip',flush=True)
    if runtime_error:raise RuntimeError(runtime_error)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Step97 mapped point-to-point navigation, frozen Step81 SAC + original mesh wake."""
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
    return LivePipeline(device), {k:v[1] for k,v in p.items()}


# Axis-aligned static obstacle boxes: (center_x, center_y, half_x, half_y).
def course(start, distance, enabled):
    return [(start[0]+.325*distance,start[1]+.25,.32,.55),
            (start[0]+.675*distance,start[1]-.25,.32,.55)] if enabled else []

def segment_blocked(a,b,box,margin):
    """Closed slab intersection, including corner touches."""
    x,y,hx,hy=box; lo=np.array([x-hx-margin,y-hy-margin]);hi=np.array([x+hx+margin,y+hy+margin]);a=np.asarray(a);v=np.asarray(b)-a
    t0,t1=0.,1.
    for k in range(2):
        if abs(v[k])<1e-12:
            if not lo[k]<=a[k]<=hi[k]:return False
        else:
            t,u=sorted(((lo[k]-a[k])/v[k],(hi[k]-a[k])/v[k]));t0=max(t0,t);t1=min(t1,u)
            if t0>t1:return False
    return True

def plan_route(start,goal,boxes,clearance=.65):
    """Visibility graph over inflated rectangle corners; Dijkstra shortest path."""
    import heapq
    nodes=[np.array(start,float),np.array(goal,float)]
    for x,y,hx,hy in boxes:
        for sx in (-1,1):
            for sy in (-1,1):
                nodes.append(np.array([x+sx*(hx+clearance+.12),y+sy*(hy+clearance+.12)]))
    nodes=[p for i,p in enumerate(nodes) if i<2 or not any(segment_blocked(p,p,b,clearance) for b in boxes)]
    require(not any(segment_blocked(p,p,b,clearance) for p in nodes[:2] for b in boxes),'start or goal inside obstacle clearance')
    graph=[[] for _ in nodes]
    for i,p in enumerate(nodes):
        for j in range(i+1,len(nodes)):
            q=nodes[j]
            if not any(segment_blocked(p,q,b,clearance) for b in boxes):
                cost=float(np.linalg.norm(p-q));graph[i].append((j,cost));graph[j].append((i,cost))
    dist={0:0.};parent={};heap=[(0.,0)]
    while heap:
        g,i=heapq.heappop(heap)
        if g>dist[i]:continue
        if i==1:break
        for j,c in graph[i]:
            if g+c<dist.get(j,float('inf')):dist[j]=g+c;parent[j]=i;heapq.heappush(heap,(g+c,j))
    require(1 in dist,'no clear path');ids=[1]
    while ids[-1]!=0:ids.append(parent[ids[-1]])
    return np.array([nodes[i] for i in ids[::-1]])

class Navigator:
    """Track known-map polyline; no sensing, no learned obstacle avoidance."""
    def __init__(self,path,speed,goal_radius=.35):
        self.path=np.asarray(path);self.i=1;self.speed=speed;self.radius=goal_radius;self.previous=self.path[0].copy();self.filtered=speed;self.integral=0.;self.correction=0.;self.age=0.
    def update(self,pos,yaw,dt=.02):
        pos=np.asarray(pos);self.age+=dt
        old=self.path[self.i-1];target=self.path[self.i];seg=target-old;u=seg/np.linalg.norm(seg)
        # Advance only after approaching the waypoint; avoid jumping across obstacle corners.
        if self.i<len(self.path)-1 and np.linalg.norm(pos-target)<.22:
            self.i+=1;self.integral=0.;self.correction=0.;self.filtered=self.speed
            old=self.path[self.i-1];target=self.path[self.i];seg=target-old;u=seg/np.linalg.norm(seg)
        along=float(np.dot(pos-old,u));normal=np.array([-u[1],u[0]]);cross=float(np.dot(pos-old,normal))
        aim=old+u*np.clip(along+.65,0.,np.linalg.norm(seg));delta=aim-pos
        desired=math.atan2(delta[1],delta[0]) if np.linalg.norm(delta)>1e-6 else math.atan2(u[1],u[0]);err=math.atan2(math.sin(desired-yaw),math.cos(desired-yaw))
        raw=float(np.dot(pos-self.previous,u)/dt);self.previous=pos.copy();self.filtered+=-math.expm1(-dt/.4)*(raw-self.filtered)
        # Same longitudinal PI gains, now in the local path frame. Reduce speed for turns.
        base=max(.15,self.speed*max(0.,math.cos(err)))
        if self.i==len(self.path)-1:base=min(base,max(.15,.8*np.linalg.norm(target-pos)))
        if self.age>=.5 and abs(err)<.45:
            e=base-self.filtered;lim=.35;integ=float(np.clip(self.integral+.375*e*dt,-lim,lim));trial=.75*e+integ
            if not ((trial>lim and e>0) or (trial<-lim and e<0)):self.integral=integ
            correction=float(np.clip(.75*e+self.integral,-lim,lim))
        else:correction=0.
        self.correction+=float(np.clip(correction-self.correction,-.30*dt,.30*dt))
        v=float(np.clip(base+self.correction,.15,.8));w=float(np.clip(-.5*cross,-.25,.25))
        world=v*u+w*normal;c,s=math.cos(yaw),math.sin(yaw)
        # Clip commands to the original nominal training ranges. Never command backwards.
        return np.array([np.clip(c*world[0]+s*world[1],.15,.8),np.clip(-s*world[0]+c*world[1],-.25,.25),np.clip(1.5*err,-.8,.8)],np.float32)
    def reached(self,pos):return bool(np.linalg.norm(np.asarray(pos)-self.path[-1])<=self.radius)

class RandomWind:
    def __init__(self,steps,minimum,maximum,period,seed):
        rng=np.random.default_rng(seed);self.vector=np.zeros((steps,3));self.nominal=np.zeros(steps);self.actual=np.zeros(steps);self.targets=[];x=np.zeros(2);z=np.zeros(2);goal=np.zeros(2);next_t=2.;alpha=-math.expm1(-.02/.65);ou=math.exp(-.02/.8)
        for k in range(steps):
            t=k*.02
            if t<2.-1e-9:continue
            if t>=next_t-1e-9:
                speed=float(rng.uniform(minimum,maximum));theta=float(rng.uniform(-math.pi,math.pi));goal=speed*np.array([math.cos(theta),math.sin(theta)]);self.targets.append(dict(time_s=t,speed_mps=speed,heading_deg=math.degrees(theta)%360));next_t+=period
            x+=alpha*(goal-x);z=ou*z+math.sqrt(1-ou*ou)*rng.normal(size=2)*.15
            vec=x+np.linalg.norm(x)*z;norm=float(np.linalg.norm(vec));vec*=min(1.,maximum/max(norm,1e-12));self.vector[k,:2]=vec;self.nominal[k]=np.linalg.norm(goal);self.actual[k]=np.linalg.norm(vec)

def main():
    ap=argparse.ArgumentParser(description='Point-to-point mapped navigation under randomized wind');ap.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof');ap.add_argument('--prepared',type=Path,required=True);ap.add_argument('--seconds',type=float,default=40.);ap.add_argument('--seed',type=int,default=701);ap.add_argument('--noise',action='store_true');ap.add_argument('--no-video',action='store_true');ap.add_argument('--friction',type=float,default=.6);ap.add_argument('--dry-run',action='store_true');ap.add_argument('--min-wind',type=float,default=8.);ap.add_argument('--max-wind',type=float,default=25.);ap.add_argument('--wind-period',type=float,default=3.);ap.add_argument('--distance',type=float,default=8.);ap.add_argument('--speed',type=float,default=.5);ap.add_argument('--clearance',type=float,default=.65);ap.add_argument('--no-obstacles',action='store_true');ap.add_argument('--device',default='cuda:0');a=ap.parse_args()
    require(0<a.seconds<=180 and 0<a.friction<=2 and 0<=a.min_wind<=a.max_wind<=70 and a.wind_period>=.5 and a.distance>=4 and .15<=a.speed<=.65 and a.clearance>=.5,'invalid settings')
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
    origin=np.asarray(c['init_state']['pos'][:2],float);goal=origin+np.array([a.distance,0.]);boxes=course(origin,a.distance,not a.no_obstacles)
    path=plan_route(origin,goal,boxes,a.clearance)
    for i,(x,y,hx,hy) in enumerate(boxes):
        spec.worldbody.add_geom(name=f'nav_obstacle_{i}',type=mj.mjtGeom.mjGEOM_BOX,pos=[x,y,.45],size=[hx,hy,.45],rgba=[.72,.42,.19,1],contype=1,conaffinity=1)
    for name,xy,col in [('A',origin,[.20,.42,.95,1]),('B',goal,[.12,.75,.28,1])]:
        spec.worldbody.add_geom(name='nav_marker_'+name,type=mj.mjtGeom.mjGEOM_CYLINDER,pos=[*xy,.008],size=[.28,.008,0.],rgba=col,contype=0,conaffinity=0)
    for i,(p1,p2) in enumerate(zip(path[:-1],path[1:])):
        delta=p2-p1;theta=math.atan2(delta[1],delta[0]);mid=(p1+p2)/2
        spec.worldbody.add_geom(name=f'nav_path_{i}',type=mj.mjtGeom.mjGEOM_BOX,pos=[*mid,.006],size=[float(np.linalg.norm(delta))/2,.018,.005],quat=[math.cos(theta/2),0.,0.,math.sin(theta/2)],rgba=[.12,.72,.28,.75],contype=0,conaffinity=0)
    m=spec.compile();m.opt.timestep=.002
    obstacle_ids={mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,f'nav_obstacle_{i}') for i in range(len(boxes))};require(-1 not in obstacle_ids,'obstacle IDs')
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
    mj.mj_forward(m,d)
    # mj_jacBodyCom uses the pelvis COM, not the whole-robot subtree COM.
    jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv))
    def state():
        R=d.xmat[b].reshape(3,3).copy();mj.mj_jacBodyCom(m,d,jp,jr,b);vel=np.r_[jr@d.qvel,jp@d.qvel];yaw=math.atan2(R[1,0],R[0,0]);return R,vel,yaw
    initial=d.xpos[b].copy();nav=Navigator(path,a.speed);nav.previous=initial[:2].copy();cmd=nav.update(initial[:2],state()[2]);last=np.zeros(14,np.float32)
    def observation():
        R,vel,_=state();return obs_frame(R,vel,d.qpos[qids],d.qvel[vids],defaults,cmd,last,c['observation_terms'],rng,a.noise)
    hist=np.repeat(observation()[None,:],4,axis=0);require(hist.shape==(4,84),'history shape')
    pipe, aero_hashes=create_aero(a.root,a.root/'G1script',c,a.device)
    body_ids=np.array([mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,n) for n in pipe.names]);require(len(body_ids)==30 and len(set(body_ids))==30 and np.all(body_ids>0),'aero body IDs')
    trace=RandomWind(round(a.seconds/.02),a.min_wind,a.max_wind,a.wind_period,a.seed)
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
    settings=dict(checkpoint_sha256=EXPECTED,actor_sha256=e['actor_file_sha256'],xml_sha256=m0['xml_sha256'],actor_parity_max_abs=error,mujoco_version=mj.__version__,duration_limit_s=a.seconds,seed=a.seed,noise=a.noise,friction=a.friction,physics_dt=.002,control_dt=.02,controlled_joints=active,mass_kg=float(m.body_mass.sum()),start=origin.tolist(),goal=goal.tolist(),path=path.tolist(),planned_length_m=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()),obstacles=boxes,clearance_m=a.clearance,goal_radius_m=nav.radius,target_speed_mps=a.speed,min_target_wind_mps=a.min_wind,max_reference_wind_mps=a.max_wind,wind_targets=trace.targets,wind_period_s=a.wind_period,aerodynamics='original Step79 mesh wake, 500 Hz, 30 robot bodies only',aero_hashes=aero_hashes,note='Known static map, not sensor-based navigation; obstacle flow wakes not modeled; turning commands are exploratory; pelvis-height fall threshold 0.45m; no auto reset.')
    print(json.dumps(settings,indent=2),flush=True)
    if a.dry_run:return
    out=a.root/'Sim2Sim'/('Step97_navigation_seed'+str(a.seed)+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    (out/'configuration.json').write_text(json.dumps(settings,indent=2));print('OUTPUT',out,flush=True)
    renderer=encoder=None;video_error=None;frames=0
    try:import cv2
    except ImportError:cv2=None
    if not a.no_video:
        try:
            require(shutil.which('ffmpeg'),'ffmpeg missing');m.vis.global_.offwidth=1920;m.vis.global_.offheight=1080
            renderer=mj.Renderer(m,height=1080,width=1920);cam=mj.MjvCamera();cam.distance=3.5;cam.azimuth=135;cam.elevation=-22
            encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','50','-i','-','-an','-c:v','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'navigation_1080p.mp4')],stdin=subprocess.PIPE)
        except Exception as exc:
            video_error=repr(exc);print('VIDEO UNAVAILABLE; continuing telemetry:',video_error,flush=True)
            if renderer:renderer.close()
            renderer=None

    rows=[];inputs=[];actions=[];states=[];wind_rows=[];fall=None;runtime_error=None;arrival=None;contact_steps=0;first_contact=None;trajectory=[initial[:2].copy()]
    def draw(frame,pos,t,wind,net):
        cv2.rectangle(frame,(20,20),(820,177),(20,28,38),-1)
        cv2.putText(frame,'G1 | A to B navigation | MuJoCo',(36,57),cv2.FONT_HERSHEY_SIMPLEX,.9,(255,255,255),2,cv2.LINE_AA)
        deg=math.degrees(math.atan2(wind[1],wind[0]))%360 if np.linalg.norm(wind)>1e-6 else 0.
        cv2.putText(frame,f'Wind: {np.linalg.norm(wind):.2f} m/s | {deg:.0f} deg | {t:.2f} s',(36,95),cv2.FONT_HERSHEY_SIMPLEX,.82,(95,220,240),2,cv2.LINE_AA)
        cv2.putText(frame,f'Goal: {np.linalg.norm(pos[:2]-goal):.2f} m remaining | Force: {np.linalg.norm(net):.1f} N',(36,132),cv2.FONT_HERSHEY_SIMPLEX,.78,(255,255,255),2,cv2.LINE_AA)
        label='FALL DETECTED' if fall is not None else ('GOAL REACHED' if arrival is not None else ('OBSTACLE CONTACT' if first_contact is not None else 'NAVIGATING'))
        cv2.putText(frame,label,(36,161),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,110,85) if fall is not None or first_contact is not None else (100,240,150),2,cv2.LINE_AA)
        # World-frame overhead inset; same scale in both axes.
        x0,y0,x1,y1=1350,20,1900,370;cv2.rectangle(frame,(x0,y0),(x1,y1),(20,28,38),-1)
        center=(origin+goal)/2;scale=min((x1-x0-60)/(a.distance+1.),(y1-y0-70)/5.)
        def pix(p):return (int(np.clip((x0+x1)/2+(p[0]-center[0])*scale,x0+8,x1-8)),int(np.clip((y0+y1)/2-(p[1]-center[1])*scale,y0+38,y1-8)))
        cv2.putText(frame,'TOP VIEW | WORLD FRAME',(x0+15,y0+28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
        for x,y,hx,hy in boxes:cv2.rectangle(frame,pix([x-hx,y+hy]),pix([x+hx,y-hy]),(190,115,55),-1)
        cv2.polylines(frame,[np.array([pix(p) for p in path],np.int32)],False,(95,180,120),2,cv2.LINE_AA)
        if len(trajectory)>1:cv2.polylines(frame,[np.array([pix(p) for p in trajectory[::3]+[trajectory[-1]]],np.int32)],False,(240,240,240),2,cv2.LINE_AA)
        for p,l in [(origin,'A'),(goal,'B')]:
            px=pix(p);cv2.circle(frame,px,8,(90,190,130),-1);cv2.putText(frame,l,(px[0]-5,px[1]-13),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2,cv2.LINE_AA)
        p=pix(pos[:2]);cv2.circle(frame,p,7,(250,220,80),-1)
        norm=np.linalg.norm(wind[:2]);end=(int(p[0]+wind[0]/max(norm,1e-9)*40),int(p[1]-wind[1]/max(norm,1e-9)*40))
        if norm>.01:cv2.arrowedLine(frame,p,end,(95,220,240),3,cv2.LINE_AA,tipLength=.25)
    try:
        with torch.inference_mode():
            for k in range(round(a.seconds/.02)):
                flat=hist.reshape(1,336).copy();action=actor(torch.from_numpy(flat)).numpy()[0];require(action.shape==(14,) and np.isfinite(action).all() and np.max(np.abs(action))<=1.00001,'invalid actor output')
                target=defaults.copy();target[act]+=.5*action;d.ctrl[aids]=target
                hit=False
                for _ in range(10):
                    mj.mj_forward(m,d);net,net_moment=wind_load(trace.vector[k]);mj.mj_step(m,d)
                    for j in range(d.ncon):
                        g1,g2=int(d.contact[j].geom1),int(d.contact[j].geom2)
                        if g1 in obstacle_ids and m.geom_bodyid[g2]>0 or g2 in obstacle_ids and m.geom_bodyid[g1]>0:hit=True
                mj.mj_forward(m,d);require(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(),'nonfinite state');require(abs(d.time-(k+1)*.02)<1e-7,'simulation time reset');require(np.max(np.abs(d.actuator_force[aids])-limits)<1e-4,'actuator force limit exceeded')
                R,vel,yaw=state();pos=d.xpos[b].copy();t=float(d.time);velocity=(pos[:2]-trajectory[-1])/.02;trajectory.append(pos[:2].copy());dist=float(np.linalg.norm(pos[:2]-goal))
                if hit:
                    contact_steps+=1
                    if first_contact is None:first_contact=t;print('OBSTACLE CONTACT',t,flush=True)
                if fall is None and pos[2]<.45:fall=t;print('FALL',t,flush=True)
                if fall is None and nav.reached(pos[:2]):arrival=t;print('GOAL REACHED',t,flush=True)
                rows.append([t,*pos,*velocity,math.degrees(yaw),*cmd,dist,nav.i,int(hit),int(fall is not None)])
                wind_rows.append([t,trace.nominal[k],trace.actual[k],*trace.vector[k],*net,*net_moment]);inputs.append(flat[0]);actions.append(action.copy());states.append(np.r_[d.qpos,d.qvel]);last=action.copy();cmd=nav.update(pos[:2],yaw);hist=np.concatenate([observation()[None,:],hist[:3]],axis=0)
                if renderer is not None:
                    try:
                        cam.lookat[:]=pos+[0,0,.12];renderer.update_scene(d,camera=cam);frame=renderer.render().copy()
                        if cv2 is not None:draw(frame,pos,t,trace.vector[k],net)
                        encoder.stdin.write(frame.tobytes());frames+=1
                    except Exception as exc:video_error=repr(exc);print('VIDEO ERROR',video_error,flush=True);renderer.close();renderer=None
                if (k+1)%50==0:print(f't={t:.2f}s xy=({pos[0]:.2f},{pos[1]:.2f}) goal={dist:.2f}m wind={trace.actual[k]:.2f}m/s waypoint={nav.i}/{len(path)-1}',flush=True)
                if arrival is not None or (fall is not None and t>=fall+2.-1e-7):break
    except Exception as exc:runtime_error=repr(exc);print('SIMULATION ERROR',runtime_error,flush=True)
    finally:
        if encoder:
            try:encoder.stdin.close();code=encoder.wait();require(code==0,'ffmpeg exit '+str(code))
            except Exception as exc:video_error=repr(exc)
        if renderer:renderer.close()
        cols=['time_s','x_m','y_m','pelvis_height_m','vx_mps','vy_mps','yaw_deg','cmd_vx','cmd_vy','cmd_yaw','goal_distance_m','waypoint','obstacle_contact','fallen']
        for name,header,data in [('telemetry.csv',cols,rows),('wind.csv',['time_s','target_mps','actual_mps','wind_x','wind_y','wind_z','force_x_n','force_y_n','force_z_n','sum_com_torque_x_nm','sum_com_torque_y_nm','sum_com_torque_z_nm'],wind_rows)]:
            with (out/name).open('w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(data)
        np.savez_compressed(out/'trace.npz',observation=np.asarray(inputs),action=np.asarray(actions),state=np.asarray(states),joint_names=names,action_joint_names=active)
        summary=dict(goal_reached=arrival is not None,arrival_time_s=arrival,fall_time_s=fall,first_obstacle_contact_s=first_contact,obstacle_contact_control_steps=contact_steps,success=arrival is not None and fall is None and first_contact is None and runtime_error is None,simulated_seconds=float(rows[-1][0]) if rows else 0.,final_goal_distance_m=float(rows[-1][10]) if rows else float(a.distance),travel_distance_m=float(np.linalg.norm(np.diff(np.asarray(trajectory),axis=0),axis=1).sum()),peak_reference_wind_mps=float(max(r[2] for r in wind_rows)) if wind_rows else None,video_frames=frames,runtime_error=runtime_error,video_error=video_error)
        (out/'result.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
        print('OUTPUT:',out,flush=True)
    if runtime_error:raise RuntimeError(runtime_error)
if __name__=='__main__':main()

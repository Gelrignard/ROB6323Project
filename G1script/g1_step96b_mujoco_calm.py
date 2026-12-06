#!/usr/bin/env python3
"""Frozen Step81 -> MuJoCo, calm diagnostic. No training or asset edits."""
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
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path.home()/'isaac/g1_wind_sac_14dof');ap.add_argument('--prepared',type=Path,required=True);ap.add_argument('--seconds',type=float,default=20.);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--noise',action='store_true');ap.add_argument('--random-reset',action='store_true');ap.add_argument('--no-video',action='store_true');ap.add_argument('--friction',type=float,default=.6);ap.add_argument('--dry-run',action='store_true');a=ap.parse_args()
    require(a.seconds>0 and 0<a.friction<=2,'invalid settings')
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
    settings=dict(checkpoint_sha256=EXPECTED,actor_sha256=e['actor_file_sha256'],xml_sha256=m0['xml_sha256'],actor_parity_max_abs=error,mujoco_version=mj.__version__,duration_s=a.seconds,seed=a.seed,noise=a.noise,random_reset=a.random_reset,friction=a.friction,physics_dt=.002,control_dt=.02,controlled_joints=active,held_joints=[n for n in names if n not in active],mass_kg=float(m.body_mass.sum()),fall_definition='pelvis below 0.45 m; torso contact cannot be reproduced by source collision mesh',wind_mps=0.,note='Nominal calm diagnostic; MuJoCo contact solver and friction differ from Newton; no retraining.')
    print(json.dumps(settings,indent=2),flush=True)
    if a.dry_run:return
    out=a.root/'Sim2Sim'/('Step96B_calm_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(parents=True)
    (out/'configuration.json').write_text(json.dumps(settings,indent=2));print('OUTPUT',out,flush=True)
    renderer=encoder=None;video_error=None;frames=0
    if not a.no_video:
        try:
            require(shutil.which('ffmpeg'),'ffmpeg missing');m.vis.global_.offwidth=1920;m.vis.global_.offheight=1080
            renderer=mj.Renderer(m,height=1080,width=1920);cam=mj.MjvCamera();cam.distance=2.65;cam.azimuth=135;cam.elevation=-15
            encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','50','-i','-','-an','-c:v','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'calm_1080p.mp4')],stdin=subprocess.PIPE)
        except Exception as exc:
            video_error=repr(exc);print('VIDEO UNAVAILABLE; continuing telemetry:',video_error,flush=True)
            if renderer:renderer.close()
            renderer=None
    rows=[];inputs=[];actions=[];states=[];fall=None;runtime_error=None
    try:
        with torch.inference_mode():
            for k in range(round(a.seconds/.02)):
                flat=hist.reshape(1,336).copy();action=actor(torch.from_numpy(flat)).numpy()[0];require(action.shape==(14,) and np.isfinite(action).all() and np.max(np.abs(action))<=1.00001,'invalid actor output')
                target=defaults.copy();target[act]+=.5*action;d.ctrl[aids]=target
                for _ in range(10):mj.mj_step(m,d)
                mj.mj_forward(m,d);require(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(),'nonfinite state')
                require(abs(d.time-(k+1)*.02)<1e-7,'simulation time reset')
                require(np.max(np.abs(d.actuator_force[aids])-limits)<1e-4,'actuator force limit exceeded')
                R,vel,yaw=state();pos=d.xpos[b].copy();t=float(d.time);vx=float((pos[0]-(rows[-1][1]+initial[0] if rows else initial[0]))/.02);vy=float((pos[1]-(rows[-1][2]+initial[1] if rows else initial[1]))/.02)
                if fall is None and pos[2]<.45:fall=t;print('FALL',t,flush=True)
                rows.append([t,pos[0]-initial[0],pos[1]-initial[1],pos[2],vx,vy,math.degrees(yaw),math.degrees(math.acos(np.clip(R[2,2],-1,1))),*cmd,float(np.max(np.abs(d.actuator_force[aids]))),int(fall is not None)])
                inputs.append(flat[0]);actions.append(action.copy());states.append(np.r_[d.qpos,d.qvel]);last=action.copy();cmd=fb.update(*pos[:2],yaw);hist=np.concatenate([observation()[None,:],hist[:3]],axis=0)
                if renderer is not None:
                    try:
                        cam.lookat[:]=pos+[0,0,.12];renderer.update_scene(d,camera=cam);encoder.stdin.write(renderer.render().tobytes());frames+=1
                    except Exception as exc:
                        video_error=repr(exc);print('VIDEO ERROR',video_error,flush=True);renderer.close();renderer=None
                if (k+1)%50==0:print(f't={t:.2f}s x={rows[-1][1]:.3f}m y={rows[-1][2]:.3f}m z={pos[2]:.3f}m vx={vx:.3f}m/s',flush=True)
                if fall is not None and t>=fall+2.-1e-7:break
    except Exception as exc:
        runtime_error=repr(exc);print('SIMULATION ERROR',runtime_error,flush=True)
    finally:
        if encoder:
            try:encoder.stdin.close();code=encoder.wait();require(code==0,'ffmpeg exit '+str(code))
            except Exception as exc:video_error=repr(exc)
        if renderer:renderer.close()
        cols=['time_s','forward_m','lateral_m','pelvis_height_m','world_vx_mps','world_vy_mps','yaw_deg','lean_deg','cmd_vx','cmd_vy','cmd_yaw','max_abs_actuator_force_nm','fallen']
        with (out/'telemetry.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(cols);w.writerows(rows)
        np.savez_compressed(out/'trace.npz',observation=np.asarray(inputs),action=np.asarray(actions),state=np.asarray(states),joint_names=names,action_joint_names=active)
        ar=np.asarray(rows);pre=ar[ar[:,12]==0] if len(rows) else np.empty((0,13));summary=dict(fall_time_s=fall,simulated_seconds=float(ar[-1,0]) if len(ar) else 0.,completed_without_fall=bool(fall is None and len(rows)==round(a.seconds/.02) and runtime_error is None),runtime_error=runtime_error,video_error=video_error,video_frames=frames)
        if len(pre):summary.update(forward_m=float(pre[-1,1]),lateral_m=float(pre[-1,2]),mean_world_vx_mps=float(pre[:,4].mean()),world_velocity_rmse_mps=float(np.sqrt(np.mean((pre[:,4]-.5)**2+pre[:,5]**2))),minimum_pelvis_m=float(pre[:,3].min()))
        (out/'result.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
        with zipfile.ZipFile(out/'Step96B_review.zip','w',zipfile.ZIP_DEFLATED) as zipf:
            for n in ['configuration.json','result.json','telemetry.csv','trace.npz']:zipf.write(out/n,n)
        print('REVIEW:',out/'Step96B_review.zip',flush=True)
    if runtime_error:raise RuntimeError(runtime_error)
if __name__=='__main__':main()
